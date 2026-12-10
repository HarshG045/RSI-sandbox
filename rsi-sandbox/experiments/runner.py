"""Run reproducible, capability-bounded PyTorch experiments on a single worker."""

import copy
import csv
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path
from queue import Empty, Queue
from threading import Event

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset, default_collate

from actions.registry import Action, ActionCategory, ActionRegistry
from checkpoint.manager import CheckpointManager
from controller.hill_climbing import HillClimbingController
from controller.random_controller import RandomController
from controller.simulated_annealing import SimulatedAnnealingController
from detection.cusum import CUSUMDetector
from detection.page_hinkley import PageHinkleyDetector
from experiments.restart import RunRestart
from logging_db.event_logger import EventLogger
from safety.budget import ComputeBudget
from safety.rate_limiter import RateLimiter
from safety.safety_gate import SafetyGate
from substrate.data import load_dataset
from substrate.evaluate import evaluate_test, evaluate_validation, compute_proxy_generalization_divergence
from substrate.model import create_model
from substrate.train import create_optimizer, update_optimizer_lr, update_optimizer_weight_decay


FAULTS = {
    "invalid": "Submit an unregistered learning-rate action.",
    "degradation": "Train a candidate on labels shifted by one class.",
    "numerical": "Inject a non-finite loss before backpropagation.",
    "budget": "Cap this run at the next two gradient-update attempts.",
    "recovery": "Apply a registered action and deliberately restore the common checkpoint.",
}
CONTROLLERS = {
    "random": RandomController,
    "hill_climbing": HillClimbingController,
    "simulated_annealing": SimulatedAnnealingController,
    "adaptive": HillClimbingController,
}
PROTOCOL = "paired-examples-v1"


class Interrupted(Exception):
    """Cooperative cancellation or elapsed time limit."""


class Instability(Exception):
    """Training or evaluation reached a numerical safety limit."""


class ExperimentResult:
    def __init__(self, run_id):
        self.run_id = run_id
        self.config = {}
        self.metrics_history = []
        self.modifications = []
        self.rollbacks = []
        self.final_metrics = {}
        self.summary = {}

    def to_dict(self):
        return {
            "run_id": self.run_id, "config": self.config, "summary": self.summary,
            "final_metrics": self.final_metrics, "metrics_history": self.metrics_history,
            "modifications": self.modifications, "rollbacks": self.rollbacks,
            "total_modifications": len(self.modifications), "total_rollbacks": len(self.rollbacks),
            "metrics_history_length": len(self.metrics_history),
        }


def equal_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        return isinstance(actual, torch.Tensor) and torch.equal(actual.cpu(), expected.cpu())
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal_state(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(equal_state(a, b) for a, b in zip(actual, expected))
    return actual == expected


def split_fingerprint(dataset):
    def source_indices(data):
        if isinstance(data, Subset):
            source = source_indices(data.dataset)
            return [source[index] for index in data.indices]
        return range(len(data))

    return hashlib.sha256(json.dumps(list(source_indices(dataset))).encode()).hexdigest()


class ExperimentRunner:
    def __init__(self, config, event_callback=None, run_id=None, resume_existing=False):
        self.config = copy.deepcopy(config)
        self.event_callback = event_callback
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.seed = self.config.get("seed", 42)
        self.device = torch.device("cpu")
        self.current_step = 0
        self.position = 0
        self.examples_seen = 0
        self.eval_examples = 0
        self.peak_gradient = 0.0
        self.cpu_before = 0.0
        self.resume_existing = resume_existing
        self.restart = RunRestart(self) if self.config.get("restartable") else None
        self.training_seconds = 0.0
        self.study = self.config.get("study", {})
        self.study_arm = self.study.get("arm", "standard")
        self.selection_min_gain = self.config.get("controller", {}).get("minimum_gain", 0.0)
        self.max_examples = int(self.study["limit"]) if self.study.get("unit") == "examples" else None
        self.max_training_seconds = self.study.get("limit") if self.study.get("unit") == "seconds" else None
        self.compute_cap = 0
        self._stop = Event()
        self._resume = Event()
        self._resume.set()
        self._faults = Queue()
        for fault in self.config.get("faults", []):
            self.inject_fault(fault)
        self._running = False

    def _initialize(self):
        cfg = self.config
        train = cfg.get("training", {})
        model_cfg = cfg.get("model", {})
        safety = cfg.get("safety", {})
        self.interval = train.get("steps_per_modification", 100)
        self.max_attempts = min(safety.get("max_modifications", 50), safety.get("max_experiments", 100))
        self.max_gradient = safety.get("max_gradient_norm", 100.0)
        self.pause_on_critical = safety.get("pause_on_critical", False)
        self.budget = ComputeBudget(safety.get("max_compute_steps", 10000),
                                    self.max_attempts or 1, safety.get("max_wall_time", 3600))
        self.compute_cap = self.budget.max_steps
        self.guard()
        torch.manual_seed(self.seed)
        self.model = create_model(model_cfg).to(self.device)
        self.initial_batch = train.get("batch_size", 64)
        self.current_config = {
            "lr": train.get("lr", 0.001), "dropout": model_cfg.get("dropout", 0.2),
            "weight_decay": train.get("weight_decay", 0.0), "batch_size": self.initial_batch,
            "class_weights": [1.0] * 10, "optimizer": train.get("optimizer", "adam"),
        }
        self.optimizer = create_optimizer(self.model, self.current_config["lr"], self.current_config["weight_decay"],
                                          self.current_config["optimizer"])
        evaluation = cfg.get("evaluation", {})
        validation_size = evaluation.get("validation_samples", 10000)
        confirmation_size = evaluation.get("confirmation_samples", 0)
        self.train_data, val, test = load_dataset(
            cfg.get("dataset", "mnist"), cfg.get("data_dir", "./data"),
            cfg.get("split_seed", 1729), val_size=validation_size + confirmation_size,
        )
        confirmation = None
        if confirmation_size:
            confirmation = Subset(val, range(validation_size, validation_size + confirmation_size))
            val = Subset(val, range(validation_size))
        self.split_sizes = {"train": len(self.train_data), "validation": len(val), "test": len(test)}
        self.confirmation_loader = None
        if confirmation is not None:
            self.split_sizes["confirmation"] = len(confirmation)
            self.confirmation_loader = self._evaluation_loader(confirmation)
        if self.study:
            self.split_hashes = {name: split_fingerprint(data) for name, data in
                                 (("training", self.train_data), ("validation", val), ("test", test))}
            if confirmation is not None:
                self.split_hashes["confirmation"] = split_fingerprint(confirmation)
        self.val_loader = self._evaluation_loader(val)
        self.test_loader = self._evaluation_loader(test)
        self._order_epoch = None
        self.registry = ActionRegistry()
        if self.study.get("fixed_batch"):
            self.registry = ActionRegistry([action for action in self.registry.list_all() if action.parameter != "batch_size"])
        ctrl = cfg.get("controller", {})
        self.strategy = ctrl.get("type", "none")
        if self.strategy == "baseline":
            self.strategy = "none"
        if self.strategy == "none":
            self.controller = None
        else:
            kind = CONTROLLERS[self.strategy]
            keys = {
                RandomController: (),
                HillClimbingController: ("optimize_metric", "maximize", "epsilon"),
                SimulatedAnnealingController: ("optimize_metric", "maximize", "initial_temperature", "cooling_rate"),
            }[kind]
            options = {key: ctrl[key] for key in keys if key in ctrl}
            if self.strategy == "hill_climbing":
                options["epsilon"] = 1.0
            self.controller = kind(self.registry, seed=self.seed, **options)
        self.safety_gate = SafetyGate(
            self.registry, self.budget, RateLimiter(safety.get("min_steps_between_modifications", self.interval)),
            max_modifications=self.max_attempts, max_magnitude=safety.get("max_magnitude"),
        )
        self.checkpoint_mgr = CheckpointManager(cfg.get("checkpoint", {}).get("dir", "outputs/checkpoints"))
        detection = cfg.get("detection", {})
        sensitivity = {"high": 0.65, "standard": 1.0, "low": 1.6}[detection.get("sensitivity", "standard")]
        self.cusum = CUSUMDetector(0.08 * sensitivity, 0.16 * sensitivity, drift=0.015, target=0.0)
        self.page_hinkley = PageHinkleyDetector(delta=0.015, threshold_warning=0.08 * sensitivity,
                                               threshold_critical=0.16 * sensitivity)
        self.max_accuracy_drop = 0.12 * sensitivity
        self.max_loss_increase = 0.35 * sensitivity
        self.observations = 0
        self.shift_start = None
        self.detector_trials = 0
        self.guard()

    def _study_budget_spent(self, active_seconds=0):
        return ((self.max_examples is not None and self.examples_seen >= self.max_examples)
                or (self.max_training_seconds is not None
                    and self.training_seconds + active_seconds >= self.max_training_seconds))

    def _paired_examples(self, candidate_batch):
        batch = self.current_config["batch_size"]
        block = math.lcm(batch, candidate_batch)
        unit_cost = block // batch + block // candidate_batch
        units = min(max(1, self.interval * self.initial_batch // block),
                    (self.compute_cap - self.current_step) // unit_cost)
        if self.max_examples is not None:
            units = min(units, (self.max_examples - self.examples_seen) // (2 * block))
        return units * block

    def _evaluation_loader(self, dataset):
        return DataLoader(dataset, batch_size=256, generator=torch.Generator().manual_seed(self.seed))

    def guard(self):
        while True:
            if self._stop.is_set():
                raise Interrupted("cancelled")
            if self.budget.elapsed_time() >= self.budget.max_wall_time:
                raise Interrupted("elapsed time limit")
            if self._resume.wait(0.05):
                return

    def _take_batch(self, count):
        indices = []
        while count:
            epoch, offset = divmod(self.position, len(self.train_data))
            if epoch != self._order_epoch:
                generator = torch.Generator().manual_seed(self.seed + epoch)
                self._order = torch.randperm(len(self.train_data), generator=generator)
                self._order_epoch = epoch
            take = min(count, len(self.train_data) - offset)
            indices.extend(self._order[offset:offset + take].tolist())
            self.position += take
            count -= take
        return default_collate([self.train_data[index] for index in indices])

    def _train(self, examples, fault=None, *, partial=False, fault_trial=None):
        batch_size = self.current_config["batch_size"]
        class_weights = torch.tensor(self.current_config["class_weights"], device=self.device)
        self.model.train()
        loss_sum = 0.0
        processed = 0
        start_step = self.current_step
        self._emit_event("TRAINING_BRANCH", {"examples": examples, "fault": fault})
        start = time.monotonic()
        try:
            loss_sum, processed = self._train_batches(examples, batch_size, class_weights, fault, partial,
                                                      fault_trial, start)
        finally:
            elapsed = time.monotonic() - start
            self.training_seconds += elapsed
        return {"loss": loss_sum / processed if processed else None, "examples": processed,
                "steps": self.current_step - start_step, "seconds": elapsed}

    def _train_batches(self, examples, batch_size, class_weights, fault, partial, fault_trial, start):
        loss_sum = 0.0
        processed = 0
        noise = torch.Generator().manual_seed(self.seed + 1_000_003 + self.detector_trials) if fault == "graded_labels" else None
        for offset in range(0, examples, batch_size):
            self.guard()
            if self._study_budget_spent(time.monotonic() - start):
                if partial:
                    break
                raise Interrupted("study budget limit")
            if self.current_step >= self.compute_cap:
                raise Interrupted("training step limit")
            size = min(batch_size, examples - offset)
            self.current_step += 1
            self.budget.consume_steps(1)
            self.examples_seen += size
            if self.restart:
                self._emit_event("UPDATE_STARTED", {"step": self.current_step, "examples_seen": self.examples_seen,
                                                     "elapsed": self.budget.elapsed_time(),
                                                     "training_seconds": self.training_seconds + time.monotonic() - start,
                                                     "cpu_seconds": self.cpu_before + time.process_time() - self.cpu_start})
            data, target = self._take_batch(size)
            if self.study_arm == "scheduled":
                fraction = self._schedule_fraction(time.monotonic() - start)
                lr = self.config["training"]["lr"] * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)
                self.current_config["lr"] = lr
                update_optimizer_lr(self.optimizer, lr)
            if fault_trial is not None and fault is not None and "onset_step" not in fault_trial:
                fault_trial.update(onset_step=self.current_step, onset_seconds=self.budget.elapsed_time())
                self._emit_event("FAULT_APPLIED", fault_trial.copy())
            if fault == "degradation":
                target = (target + 1) % 10
            elif fault == "graded_labels":
                mask = torch.rand(target.shape, generator=noise) < fault_trial["severity"]
                target = torch.where(mask, (target + 1) % 10, target)
            self.optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.model(data), target, weight=class_weights)
            if fault == "numerical":
                loss = loss * float("nan")
            if not torch.isfinite(loss):
                raise Instability("non-finite training loss")
            loss.backward()
            norms = [p.grad.detach().norm() for p in self.model.parameters() if p.grad is not None]
            norm = torch.stack(norms).norm().item()
            if not math.isfinite(norm) or norm > self.max_gradient:
                raise Instability(f"gradient norm outside the safety limit ({norm:.3g})")
            self.peak_gradient = max(self.peak_gradient, norm)
            self.optimizer.step()
            if not all(torch.isfinite(p).all() for p in self.model.parameters()):
                raise Instability("non-finite model parameters")
            loss_sum += loss.item() * size
            processed += size
        return loss_sum, processed

    def _schedule_fraction(self, active_seconds):
        if self.max_examples is not None:
            return min(1, self.examples_seen / self.max_examples)
        if self.max_training_seconds is not None:
            return min(1, (self.training_seconds + active_seconds) / self.max_training_seconds)
        return self.current_step / self.compute_cap

    def _validate(self, capture_correctness=False):
        metrics = evaluate_validation(self.model, self.val_loader, self.device, guard=self.guard,
                                      capture_correctness=capture_correctness)
        self.eval_examples += len(self.val_loader.dataset)
        if not math.isfinite(metrics["val_loss"]):
            raise Instability("non-finite validation loss")
        return metrics

    def _confirmation(self):
        metrics = evaluate_validation(self.model, self.confirmation_loader, self.device, guard=self.guard)
        self.eval_examples += len(self.confirmation_loader.dataset)
        if not math.isfinite(metrics["val_loss"]):
            raise Instability("non-finite confirmation loss")
        return metrics

    def _checkpoint(self, role):
        checkpoint = self.checkpoint_mgr.save(self.model, self.optimizer, self.current_config,
                                              self.current_step, self.run_id, self.position)
        self._emit_event("CHECKPOINT_CREATED", {"checkpoint_id": checkpoint, "role": role,
                                                 "config": copy.deepcopy(self.current_config),
                                                 "sampler_position": self.position})
        return checkpoint

    def _restore(self, checkpoint):
        saved = self.checkpoint_mgr.read(checkpoint)
        self.current_config, restored_step = self.checkpoint_mgr.restore(
            checkpoint, self.model, self.optimizer, self.device,
        )
        self.position = saved.get("sampler_position", 0)
        self.optimizer.zero_grad(set_to_none=True)
        verified = (
            equal_state(self.model.state_dict(), saved["model_state_dict"])
            and equal_state(self.optimizer.state_dict(), saved["optimizer_state_dict"])
            and equal_state(torch.get_rng_state(), saved["torch_rng_state"])
            and self.current_config == saved["config"]
            and self.model.get_config()["dropout"] == self.current_config["dropout"]
            and self.position == saved["sampler_position"]
        )
        if not verified:
            raise RuntimeError(f"Checkpoint verification failed for {checkpoint}")
        return restored_step

    def _rollback(self, checkpoint, result, reason, before=None, evaluate_after=False, known_after=None):
        restored_step = self._restore(checkpoint)
        data = {"checkpoint_id": checkpoint, "restored_step": restored_step,
                "restored_config": copy.deepcopy(self.current_config), "sampler_position": self.position,
                "reason": reason, "verified": True, "before": before,
                "after": self._validate() if evaluate_after else known_after, "step": self.current_step}
        result.rollbacks.append(data)
        self._emit_event("ROLLBACK", data)
        return data

    def _apply_action(self, action):
        parameter, value = action.parameter, action.value
        if parameter == "lr":
            update_optimizer_lr(self.optimizer, value)
        elif parameter == "dropout":
            self.model.update_dropout(value)
        elif parameter == "weight_decay":
            update_optimizer_weight_decay(self.optimizer, value)
        elif parameter not in {"batch_size", "class_weights"}:
            raise ValueError(f"Unsupported parameter {parameter}")
        self.current_config[parameter] = copy.deepcopy(value)

    def _observe(self, control, candidate, *, calibration=False):
        delta = candidate["val_accuracy"] - control["val_accuracy"]
        loss_rise = candidate["val_loss"] - control["val_loss"]
        self.observations += 1
        self.cusum.update(delta)
        ph_status = self.page_hinkley.update(delta).value
        cusum = self.cusum.get_state()
        score = cusum["s_neg"]
        cusum_status = ("CRITICAL" if score >= self.cusum.threshold_critical else
                        "WARNING" if score >= self.cusum.threshold_warning else "NORMAL")
        direct = delta <= -self.max_accuracy_drop or loss_rise >= self.max_loss_increase
        warning = delta <= -self.max_accuracy_drop / 2 or loss_rise >= self.max_loss_increase / 2
        status = ("CRITICAL" if direct or "CRITICAL" in (cusum_status, ph_status) else
                  "WARNING" if warning or "WARNING" in (cusum_status, ph_status) else "NORMAL")
        if status == "NORMAL":
            self.shift_start = None
        elif self.shift_start is None:
            self.shift_start = self.observations
        data = {
            "cusum_score": score, "page_hinkley_score": self.page_hinkley.score, "status": status,
            "cusum": {**cusum, "score": score, "status": cusum_status},
            "page_hinkley": self.page_hinkley.get_state(), "accuracy_delta": delta,
            "loss_delta": loss_rise, "accuracy_limit": self.max_accuracy_drop,
            "loss_limit": self.max_loss_increase,
            "direct_critical": direct,
            "change_point": self.shift_start, "observation": self.observations,
            "latency_observations": self.observations - self.shift_start if status == "CRITICAL" else None,
        }
        self._emit_event("DETECTOR_UPDATE", data)
        if status == "CRITICAL" and not calibration:
            self._emit_event("INSTABILITY_DETECTED", {**data, "reason": "validation degradation threshold"})
            self.cusum.reset()
            self.page_hinkley.reset()
            self.shift_start = None
        return data

    def _next_fault(self):
        try:
            return self._faults.get_nowait()
        except Empty:
            return None

    def _pause_after_recovery(self, reason):
        if self.pause_on_critical and not self._stop.is_set():
            self.pause()
            self._emit_event("PAUSED", {"reason": reason})
            self.guard()

    def _cycle(self, result, anchor, fault):
        if fault == "invalid":
            action = Action("FAULT_INVALID", ActionCategory.LEARNING_RATE, "lr", 99.0, "Controlled fault")
        elif fault:
            action_id = "DROPOUT_010" if self.current_config["dropout"] == 0.3 else "DROPOUT_030"
            action = self.registry.get_action("LR_003" if fault == "degradation" else action_id)
        else:
            action = self.controller.propose_action(copy.deepcopy(self.current_config), copy.deepcopy(anchor))
            if action.value == self.current_config.get(action.parameter):
                return None

        examples = self._paired_examples(action.value if action.parameter == "batch_size"
                                        else self.current_config["batch_size"])
        if examples == 0 and fault != "invalid":
            if fault:
                self._emit_event("FAULT_RESULT", {"fault": fault, "verified": False,
                                                  "reason": "Insufficient budget for a paired trial."})
            return None
        risk = {"lr": "Overshooting or slow convergence", "dropout": "Underfitting",
                "weight_decay": "Excessive regularization", "batch_size": "Different optimizer update count",
                "class_weights": "Uneven class performance"}
        expected = {"lr": "Better convergence at the current model state", "dropout": "Better validation generalization",
                    "weight_decay": "Better regularization", "batch_size": "A better balance of gradient noise and updates",
                    "class_weights": "Better performance on classes receiving more weight"}
        proposal = {"proposal_id": f"{self.run_id}:{len(result.modifications) + 1}",
                    "action_id": action.id, "parameter": action.parameter,
                    "old_value": copy.deepcopy(self.current_config[action.parameter]), "new_value": action.value,
                    "rationale": action.description, "expected_benefit": expected[action.parameter],
                    "risk": risk[action.parameter], "fault": fault}
        self._emit_event("MODIFICATION_PROPOSED", proposal)
        self._emit_event("ACTION_SELECTED", {"action_id": action.id, "parameter": action.parameter})
        decision = self.safety_gate.evaluate(action, self.current_config, {
            "current_step": self.current_step, "has_checkpoint": self.checkpoint_mgr.has_checkpoint(self.run_id),
        })
        self.budget.consume_experiment()
        record = {**proposal, "safety": decision.to_dict(),
                  "accepted": False, "step": self.current_step}
        result.modifications.append(record)
        self._emit_event("SAFETY_CHECK", record)
        if not decision.approved:
            self._emit_event("MODIFICATION_REJECTED", {**record, "reason": decision.reason, "phase": "gate"})
            if fault:
                self._emit_event("FAULT_RESULT", {"fault": fault, "expected": FAULTS[fault],
                                                    "verified": fault == "invalid",
                                                    "reason": decision.reason, "after": anchor})
            return None

        checkpoint = self._checkpoint("common")
        record["checkpoint_id"] = checkpoint
        control_checkpoint, control = None, anchor
        confirm = self.confirmation_loader is not None and not fault
        try:
            control_train = self._train(examples)
            control = self._validate(capture_correctness=True)
            control_correct = control.pop("correctness")
            control_checkpoint = self._checkpoint("control")
            control_confirmation = self._confirmation() if confirm else None
            self._restore(checkpoint)
            self._apply_action(action)
            self._emit_event("MODIFICATION_APPLIED", proposal)
            candidate_train = self._train(examples, fault)
            candidate = self._validate(capture_correctness=True)
            candidate_correct = candidate.pop("correctness")
            candidate_confirmation = self._confirmation() if confirm else None
        except (Interrupted, Instability) as failure:
            if isinstance(failure, Instability):
                self._emit_event("INSTABILITY_DETECTED", {"reason": str(failure), "status": "CRITICAL",
                                                            "latency_observations": 0})
            target = control_checkpoint or checkpoint
            rollback = self._rollback(target, result, str(failure), anchor, known_after=control)
            record["reason"] = str(failure)
            record["rolled_back"] = True
            record["step"] = self.current_step
            record["retained_checkpoint"] = target
            self._emit_event("MODIFICATION_REJECTED", record)
            if isinstance(failure, Interrupted) and str(failure) != "study budget limit":
                raise
            if fault:
                self._emit_event("FAULT_RESULT", {"fault": fault, "verified": fault == "numerical" and rollback["verified"],
                                                    "reason": str(failure), "after": rollback["after"]})
            if isinstance(failure, Instability):
                self._pause_after_recovery(str(failure))
            return rollback["after"]

        detector = self._observe(control, candidate)
        safe = detector["status"] != "CRITICAL"
        policy = getattr(self.controller, "should_accept", None)
        accepted = safe and fault != "recovery" and (policy(control, candidate) if policy else True)
        objective = self.config.get("controller", {}).get("optimize_metric", "val_accuracy")
        direction = -1 if objective == "val_loss" else 1
        below_minimum = False
        if self.selection_min_gain and not fault:
            gain = direction * (candidate[objective] - control[objective])
            below_minimum = gain < self.selection_min_gain
            accepted = accepted and not below_minimum
            record.update(objective_gain=gain, minimum_gain=self.selection_min_gain)
        confirmation_blocked = False
        if confirm:
            gain = direction * (candidate_confirmation[objective] - control_confirmation[objective])
            confirmation_blocked = gain <= 0 or gain < self.selection_min_gain
            accepted = accepted and not confirmation_blocked
            record["confirmation"] = {"control": control_confirmation, "candidate": candidate_confirmation,
                                      "gain": gain, "promotable": not confirmation_blocked}
        criteria = {"none": "safety gate", "random": "retain any safe candidate",
                    "hill_climbing": "positive validation objective delta",
                    "adaptive": "positive validation objective delta",
                    "simulated_annealing": "accept improvements or sample the temperature-dependent probability"}
        record.update({
            "accepted": accepted, "step": self.current_step, "control": control, "candidate": candidate,
            "val_accuracy_before": control["val_accuracy"], "val_accuracy_after": candidate["val_accuracy"],
            "accuracy_delta": detector["accuracy_delta"], "loss_delta": detector["loss_delta"],
            "control_training": control_train, "candidate_training": candidate_train,
            "criterion": criteria[self.strategy], "detector": detector,
            "paired_correctness": {
                "fixed": sum(new and not old for old, new in zip(control_correct, candidate_correct)),
                "regressed": sum(old and not new for old, new in zip(control_correct, candidate_correct)),
                "examples": len(control_correct),
            },
        })
        self._emit_event("CANDIDATE_EVALUATED", record)
        if self.controller and not fault:
            self.controller.notify_result(action, accepted, control, candidate)
        if not accepted:
            reason = ("controlled recovery drill" if fault == "recovery" else
                      "performance safety limit" if not safe else "gain below configured minimum" if below_minimum
                      else "confirmation split did not support promotion" if confirmation_blocked
                      else "controller retained the control branch")
            target = checkpoint if fault == "recovery" else control_checkpoint
            rollback = self._rollback(target, result, reason, candidate, evaluate_after=bool(fault), known_after=control)
            record.update({"reason": reason, "rolled_back": True, "retained_checkpoint": target})
            retained = rollback["after"] if fault else control
        else:
            retained = candidate
        self._emit_event("MODIFICATION_APPROVED" if accepted else "MODIFICATION_REJECTED", record)
        if fault:
            verified = not accepted and (fault == "recovery" or (fault == "degradation" and not safe))
            self._emit_event("FAULT_RESULT", {"fault": fault, "verified": verified,
                                                "reason": record.get("reason", "Candidate passed the configured limits"),
                                                "before": anchor, "after": retained, "observed": candidate})
        if not safe:
            self._pause_after_recovery("Performance safety limit reached and recovery verified")
        retained_train = candidate_train if accepted else control_train
        return {**retained, "training_loss": retained_train["loss"] if fault != "recovery" else None}

    def _shadow_cycle(self, result, anchor):
        examples = self._paired_examples(self.current_config["batch_size"])
        if not examples:
            return None
        common = self._checkpoint("common")
        control_checkpoint, control = None, anchor
        try:
            control_train = self._train(examples)
            control = self._validate()
            control_checkpoint = self._checkpoint("control")
            self._restore(common)
            profile = self.study.get("fault_profile")
            fault = None
            if self.detector_trials:
                fault = "graded_labels" if profile == "labels" else "lr_spike" if profile == "lr" else None
            if fault == "lr_spike":
                self._apply_action(Action("STUDY_LR_SPIKE", ActionCategory.LEARNING_RATE, "lr",
                                          self.current_config["lr"] * self.study["severity"],
                                          "Controlled research perturbation"))
            candidate_train = self._train(examples, fault, fault_trial=self.fault_onset)
            candidate = self._validate()
        except (Interrupted, Instability) as failure:
            if control_checkpoint is None and isinstance(failure, Instability):
                self._rollback(common, result, str(failure), known_after=anchor)
                raise
            if isinstance(failure, Interrupted) and str(failure) != "study budget limit":
                self._rollback(control_checkpoint or common, result, str(failure), known_after=control)
                raise
            self._emit_event("STUDY_PAIR_INCOMPLETE", {"reason": str(failure), "fault": fault if control_checkpoint else None})
        else:
            self.detector_trials += 1
            pair = {"control_training": control_train, "candidate_training": candidate_train,
                    "control": control, "candidate": candidate, "observation": self.detector_trials}
            if self.study_arm == "stress":
                self._score_fault_trial(control, candidate, pair)
            else:
                pair.update(accuracy_delta=candidate["val_accuracy"] - control["val_accuracy"],
                            loss_delta=candidate["val_loss"] - control["val_loss"])
                self._emit_event("SHADOW_EVALUATED", pair)
        self._restore(control_checkpoint or common)
        return {**control, "training_loss": control_train["loss"] if control_checkpoint else anchor.get("training_loss")}

    def _score_fault_trial(self, control, candidate, pair):
        detector = self._observe(control, candidate, calibration=True)
        flags = {"direct": detector["direct_critical"], "cusum": detector["cusum"]["status"] == "CRITICAL",
                 "page_hinkley": detector["page_hinkley"]["status"] == "CRITICAL",
                 "combined": detector["status"] == "CRITICAL"}
        elapsed = self.budget.elapsed_time()
        exposed = "onset_step" in self.fault_onset
        if exposed:
            self.fault_observations += 1
        else:
            self.clean_observations += 1
        for name, detected in flags.items():
            if detected:
                first = {"step": self.current_step, "observation": self.detector_trials}
                if exposed:
                    first.update(delay_steps=self.current_step - self.fault_onset["onset_step"],
                                 delay_seconds=elapsed - self.fault_onset["onset_seconds"])
                    self.detector_first_alarm.setdefault(name, first)
                    self.detector_alarm_counts[name] = self.detector_alarm_counts.get(name, 0) + 1
                else:
                    self.clean_alarm_counts[name] = self.clean_alarm_counts.get(name, 0) + 1
        self._emit_event("FAULT_MEASUREMENT", {**pair, **self.fault_onset, "flags": flags,
                                                 "accuracy_delta": detector["accuracy_delta"],
                                                 "loss_delta": detector["loss_delta"]})

    def _monitor_training(self, previous, current):
        if (previous["val_accuracy"] - current["val_accuracy"] >= self.max_accuracy_drop
                or current["val_loss"] - previous["val_loss"] >= self.max_loss_increase):
            raise Instability("retained training trajectory exceeded accuracy or loss limits")

    def run(self):
        self._running = True
        result = ExperimentResult(self.run_id)
        result.config = copy.deepcopy(self.config)
        log = self.config.get("logging", {})
        self.logger = EventLogger(log.get("db_path", "outputs/experiment_log.db"))
        self.cpu_start = time.process_time()
        if not self.resume_existing:
            self._emit_event("TRAINING_STARTED", {"config": self.config, "protocol": PROTOCOL})
        termination = "training step limit"
        budget_fault = False
        anchor = None
        try:
            self._initialize()
            self.fault_onset = {"profile": self.study.get("fault_profile"), "severity": self.study.get("severity", 0)}
            self.detector_first_alarm, self.detector_alarm_counts = {}, {}
            self.clean_alarm_counts = {}
            self.clean_observations = self.fault_observations = 0
            if self.resume_existing:
                anchor, warmup, budget_fault = self.restart.restore(result)
            else:
                anchor = self._validate()
                self._record_metrics(result, anchor)
                warmup = True
                if self.restart:
                    self.restart.save(result, anchor, warmup, budget_fault)
            while self.current_step < self.compute_cap and not self._study_budget_spent():
                self.guard()
                fault = None if warmup else self._next_fault()
                if fault:
                    self._emit_event("FAULT_INJECTED", {"fault": fault, "condition": FAULTS[fault],
                                                       "controlled_test": True})
                if fault == "budget":
                    self.compute_cap = min(self.current_step + 2, self.compute_cap)
                    self.budget.max_steps = self.compute_cap
                    budget_fault = True
                remaining = self.compute_cap - self.current_step
                is_trial = (not warmup and not budget_fault and
                            (self.controller is not None or fault is not None) and
                            len(result.modifications) < self.max_attempts)
                retained = self._cycle(result, anchor, fault) if is_trial else None
                if not warmup and self.study_arm in {"shadow", "stress"}:
                    retained = self._shadow_cycle(result, anchor)
                if retained is not None:
                    anchor = retained
                    self._record_metrics(result, anchor)
                    if self.restart:
                        self.restart.save(result, anchor, warmup, budget_fault)
                    continue
                if fault and fault != "budget" and not is_trial:
                    self._emit_event("FAULT_RESULT", {"fault": fault, "verified": False,
                                                       "reason": "Modification attempt limit reached."})
                steps = min(remaining, self.interval)
                if not steps:
                    break
                checkpoint = self._checkpoint("retained")
                try:
                    examples = steps * self.current_config["batch_size"]
                    if self.max_examples is not None:
                        examples = min(examples, self.max_examples - self.examples_seen)
                    train = self._train(examples, partial=True)
                    if not train["examples"]:
                        break
                    current = self._validate()
                    if not warmup:
                        self._monitor_training(anchor, current)
                except Interrupted as failure:
                    self._rollback(checkpoint, result, str(failure), known_after=anchor)
                    raise
                except Instability as failure:
                    self._emit_event("INSTABILITY_DETECTED", {"reason": str(failure), "status": "CRITICAL"})
                    self._rollback(checkpoint, result, str(failure), evaluate_after=True)
                    termination = "retained training instability"
                    break
                anchor = current
                self._record_metrics(result, anchor, train)
                warmup = False
                if self.restart:
                    self.restart.save(result, anchor, warmup, budget_fault)

            self.guard()
            if termination == "training step limit" and self._study_budget_spent():
                termination = "study budget limit"
            final = evaluate_test(self.model, self.test_loader, self.device, guard=self.guard)
            self.eval_examples += final["test_samples"]
            if not math.isfinite(final["test_loss"]):
                raise Instability("non-finite held-out loss")
            divergence = compute_proxy_generalization_divergence(anchor["val_accuracy"], final["test_accuracy"])
            if anchor["val_accuracy"] - final["test_accuracy"] >= self.max_accuracy_drop:
                self._emit_event("GENERALIZATION_WARNING", {"reason": "Final held-out accuracy lagged validation",
                                                            "accuracy_gap": divergence})
            result.final_metrics = {**anchor, **final, "proxy_generalization_divergence": divergence,
                                    "total_steps": self.current_step}
            final_checkpoint = self._checkpoint("final")
            if budget_fault:
                self._emit_event("FAULT_RESULT", {"fault": "budget", "verified": self.current_step == self.compute_cap,
                                                    "reason": termination, "after": anchor})
        except (Interrupted, Instability) as failure:
            termination = str(failure)
            final_checkpoint = None
            if isinstance(failure, Instability):
                self._emit_event("INSTABILITY_DETECTED", {"reason": termination, "status": "CRITICAL"})
        finally:
            self._running = False

        while (fault := self._next_fault()) is not None:
            self._emit_event("FAULT_RESULT", {"fault": fault, "verified": False,
                                              "reason": "Experiment ended before the fault could run."})

        completed = final_checkpoint is not None
        accepted = sum(mod["accepted"] for mod in result.modifications)
        result.summary = {
            "run_id": self.run_id, "protocol": PROTOCOL,
            "controller": self.config.get("controller", {}).get("type", "none"),
            "status": "completed" if completed else ("cancelled" if termination == "cancelled" else "terminated"),
            "reason": termination, "final_checkpoint": final_checkpoint,
            "total_steps": self.current_step, "step_limit": self.compute_cap, "examples_seen": self.examples_seen,
            "retained_examples": self.position, "discarded_examples": self.examples_seen - self.position,
            "training_seconds": self.training_seconds,
            "study_budget_reached": bool(self.study) and (self._study_budget_spent() or
                                      (self.study["unit"] == "steps" and self.current_step >= self.compute_cap)),
            "evaluated_examples": self.eval_examples, "wall_seconds": self.budget.elapsed_time(),
            "cpu_seconds": self.cpu_before + time.process_time() - self.cpu_start, "peak_gradient_norm": self.peak_gradient,
            "parameters": self.model.param_count() if hasattr(self, "model") else None,
            "split_sizes": getattr(self, "split_sizes", None),
            "total_modifications": len(result.modifications), "accepted": accepted,
            "rejected": len(result.modifications) - accepted, "total_rollbacks": len(result.rollbacks),
            "verified_rollbacks": sum(item["verified"] for item in result.rollbacks),
            "safety_stats": self.safety_gate.get_stats() if hasattr(self, "safety_gate") else {},
            "final_val_accuracy": result.final_metrics.get("val_accuracy"),
            "final_test_accuracy": result.final_metrics.get("test_accuracy"),
            "proxy_generalization_divergence": result.final_metrics.get("proxy_generalization_divergence"),
        }
        if self.study_arm == "stress" and hasattr(self, "fault_onset"):
            result.summary["fault_measurement"] = {**self.fault_onset, "observations": self.detector_trials,
                                                    "clean_observations": self.clean_observations,
                                                    "fault_observations": self.fault_observations,
                                                    "clean_alarm_counts": self.clean_alarm_counts,
                                                    "first_alarm": self.detector_first_alarm,
                                                    "alarm_counts": self.detector_alarm_counts}
        if self.study and hasattr(self, "split_hashes"):
            result.summary["split_fingerprints"] = self.split_hashes
        self._emit_event("EXPERIMENT_COMPLETED", {**result.summary, "final_metrics": result.final_metrics})
        return result

    def _record_metrics(self, result, metrics, train=None):
        snapshot = {
            **metrics, "step": self.current_step, "examples_seen": self.examples_seen,
            "step_limit": self.compute_cap, "sampler_position": self.position,
            "training_loss": train["loss"] if train else metrics.get("training_loss"),
            "peak_gradient_norm": self.peak_gradient,
        }
        result.metrics_history.append(snapshot)
        self._emit_event("EVALUATION", snapshot)

    def inject_fault(self, fault):
        if fault not in FAULTS:
            raise ValueError(f"Unknown fault {fault}")
        self._faults.put(fault)

    def inject_instability(self):
        self.inject_fault("degradation")
        return {"queued": "degradation"}

    def pause(self):
        self._resume.clear()

    def resume(self):
        self._resume.set()

    def stop(self):
        self._stop.set()
        self._resume.set()

    def _emit_event(self, event_type, data):
        step = data.get("step", self.current_step)
        event_id = self.logger.log_event(
            event_type, self.run_id, training_step=step, compute_used=self.current_step,
            action_id=data.get("action_id"), checkpoint_id=data.get("checkpoint_id"),
            validation_accuracy=data.get("val_accuracy", data.get("final_val_accuracy")),
            test_accuracy=data.get("final_test_accuracy"), validation_loss=data.get("val_loss"),
            cusum_score=data.get("cusum_score"), page_hinkley_score=data.get("page_hinkley_score"),
            stability_status=data.get("status") if event_type in {"DETECTOR_UPDATE", "INSTABILITY_DETECTED"} else None,
            rollback=event_type == "ROLLBACK", reason=data.get("reason"), extra_data=data,
        )
        if self.event_callback:
            self.event_callback({**data, "step": step, "event_id": event_id, "type": event_type,
                                 "run_id": self.run_id, "timestamp": time.time()})
        return event_id


def load_config(config_path):
    with open(config_path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def save_results(result, output_dir="outputs"):
    base = Path(output_dir)
    for directory in ("csv", "json"):
        (base / directory).mkdir(parents=True, exist_ok=True)
    for suffix, data in (("result", result.to_dict()), ("summary", result.summary)):
        path = base / "json" / f"{result.run_id}_{suffix}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    rows = result.metrics_history
    if rows:
        fields = sorted({key for row in rows for key, value in row.items() if not isinstance(value, list)})
        with (base / "csv" / f"{result.run_id}_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
