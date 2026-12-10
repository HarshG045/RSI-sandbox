"""Durable decision-boundary recovery using checkpoint files and the SQLite audit."""

import json
import os
import time
from contextlib import closing
from pathlib import Path
from queue import SimpleQueue

import torch

from actions.registry import Action
from detection.cusum import StabilityStatus
from safety.safety_gate import SafetyDecision


def restart_path(config, run_id):
    return Path(config.get("checkpoint", {}).get("dir", "outputs/checkpoints")) / run_id / "resume.pt"


class RunRestart:
    def __init__(self, runner):
        self.runner = runner
        self.path = restart_path(runner.config, runner.run_id)

    def save(self, result, anchor, warmup, budget_fault):
        runner = self.runner
        checkpoint = runner._checkpoint("restart")
        boundary = runner._emit_event("RESTART_BOUNDARY", {"checkpoint_id": checkpoint})
        controller = runner.controller
        state = {
            "version": 1, "run_id": runner.run_id, "checkpoint": checkpoint, "boundary": boundary,
            "anchor": anchor, "warmup": warmup, "budget_fault": budget_fault,
            "result": {"metrics_history": result.metrics_history, "modifications": result.modifications,
                       "rollbacks": result.rollbacks},
            "elapsed": runner.budget.elapsed_time(), "training_seconds": runner.training_seconds,
            "cpu_seconds": runner.cpu_before + time.process_time() - runner.cpu_start,
            "examples_seen": runner.examples_seen, "eval_examples": runner.eval_examples,
            "compute_cap": runner.compute_cap, "step": runner.current_step, "peak_gradient": runner.peak_gradient,
            "experiments_used": runner.budget.experiments_used,
            "gate_decisions": [decision.to_dict() for decision in runner.safety_gate._decisions],
            "observations": runner.observations, "shift_start": runner.shift_start,
            "rate_step": runner.safety_gate.rate_limiter._last_modification_step,
            "cusum": {**vars(runner.cusum), "_status": runner.cusum.status.value},
            "page_hinkley": {**vars(runner.page_hinkley), "_status": runner.page_hinkley.status.value},
            "controller": {key: value.id if isinstance(value, Action) else value
                           for key, value in vars(controller).items() if key not in {"registry", "_rng"}}
                          if controller else None,
            "proposal_rng": controller._rng.getstate() if controller else None,
        }
        temporary = self.path.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, self.path)

    def restore(self, result):
        runner = self.runner
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["version"] != 1 or state["run_id"] != runner.run_id:
            raise ValueError("Incompatible restart state")
        with closing(runner.logger._get_connection()) as db:
            row = db.execute("SELECT rowid FROM events WHERE run_id=? AND event_id=?",
                             (runner.run_id, state["boundary"])).fetchone()
            if row is None:
                raise ValueError("Restart boundary is missing from the experiment audit")
            events = db.execute(
                """SELECT event_type, rowid, training_step, extra_data FROM events WHERE run_id=?
                   AND event_type IN ('UPDATE_STARTED','SAFETY_CHECK','FAULT_QUEUED','FAULT_INJECTED',
                                      'RESTARTED','RECOVERY_DISCARDED_TRIAL')
                   ORDER BY rowid""",
                (runner.run_id,),
            ).fetchall()
        runner.checkpoint_mgr.adopt(runner.run_id, state["checkpoint"])
        restored_step = runner._restore(state["checkpoint"])
        for key, value in state["result"].items():
            setattr(result, key, value)

        totals = {key: state[key] for key in ("step", "elapsed", "cpu_seconds", "examples_seen", "training_seconds")}
        attempts = {}
        reported_discarded = set()
        pending = list(runner.config.get("faults", []))
        decisions = state["gate_decisions"]
        rate_step = state["rate_step"]
        cap, budget_fault = state["compute_cap"], state["budget_fault"]
        for event in events:
            kind = event["event_type"]
            payload = json.loads(event["extra_data"] or "{}")
            if kind == "FAULT_QUEUED":
                pending.append(payload["fault"])
            elif kind == "FAULT_INJECTED":
                if payload["fault"] in pending:
                    pending.remove(payload["fault"])
                if payload["fault"] == "budget" and event["rowid"] > row["rowid"]:
                    cap = min(cap, event["training_step"] + 2)
                    budget_fault = True
            if event["rowid"] <= row["rowid"]:
                continue
            if kind in {"UPDATE_STARTED", "RESTARTED"}:
                totals = {key: max(value, payload[key]) for key, value in totals.items()}
            elif kind == "SAFETY_CHECK":
                attempts[payload["proposal_id"]] = payload
                decisions.append(payload["safety"])
                if payload["safety"]["approved"]:
                    rate_step = payload["step"]
            elif kind == "RECOVERY_DISCARDED_TRIAL":
                reported_discarded.add(payload["proposal_id"])
        runner.current_step = totals["step"]
        runner.examples_seen = totals["examples_seen"]
        runner.training_seconds = totals["training_seconds"]
        runner.cpu_before = totals["cpu_seconds"]
        runner.cpu_start = time.process_time()
        runner.eval_examples = state["eval_examples"]
        runner.peak_gradient = state["peak_gradient"]
        runner.compute_cap = runner.budget.max_steps = cap
        runner.budget.steps_used = totals["step"]
        runner.budget.experiments_used = state["experiments_used"] + len(attempts)
        runner.budget._start_time = time.monotonic() - totals["elapsed"]
        runner.safety_gate._decisions = [SafetyDecision(**item) for item in decisions]
        runner.safety_gate._modification_count = sum(item["approved"] for item in decisions)
        runner.safety_gate.rate_limiter._last_modification_step = rate_step
        runner.observations, runner.shift_start = state["observations"], state["shift_start"]
        for detector, name in ((runner.cusum, "cusum"), (runner.page_hinkley, "page_hinkley")):
            values = state[name].copy()
            values["_status"] = StabilityStatus(values["_status"])
            vars(detector).update(values)
        if runner.controller:
            fields = state["controller"].copy()
            if fields.get("_last_proposed"):
                fields["_last_proposed"] = runner.registry.get_action(fields["_last_proposed"])
            vars(runner.controller).update(fields)
            runner.controller._rng.setstate(state["proposal_rng"])
        runner._faults = SimpleQueue()
        for fault in pending:
            runner._faults.put(fault)
        for proposal_id, attempt in attempts.items():
            record = {**attempt, "reason": "Uncommitted trial discarded during restart", "accepted": False}
            result.modifications.append(record)
            if proposal_id not in reported_discarded:
                runner._emit_event("RECOVERY_DISCARDED_TRIAL", record)
        runner._emit_event("RESTARTED", {**totals, "checkpoint_id": state["checkpoint"], "restored_step": restored_step,
                                         "charged_updates_since_boundary": runner.current_step - restored_step,
                                         "reason": "Resumed from a verified decision boundary"})
        return state["anchor"], state["warmup"], budget_fault
