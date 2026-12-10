"""
Demo Simulation Runner — High-Fidelity Autonomous Demonstration Engine.

Generates realistic step-by-step telemetry events for demonstrations:
1. Baseline Phase (Initial learning and convergence)
2. Autonomous Optimization Phase (Self-modification proposals, safety gate approval, checkpoints)
3. Destabilizing Anomaly Phase (Explosive LR/dropout injection, performance degradation)
4. Real-time Detection Phase (CUSUM & Page-Hinkley thresholds breached, warnings/critical alerts)
5. Instantaneous Rollback & State Restoration (Restoring clean checkpoint, recovering accuracy)
6. Stabilized Convergence & Completion (Audit log written to SQLite database).
"""

import time
import uuid
import math
import random
from typing import Dict, Any, Optional, Callable
from logging_db.event_logger import EventLogger, EventType


class DemoSimulationRunner:
    """
    Simulated experiment runner for fast interactive demonstrations.
    Emits real-time WebSocket events and writes to SQLite database.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        event_callback: Optional[Callable] = None,
        step_interval: float = 0.35,  # Speed in seconds per step (~15-20s total demo)
    ):
        self.config = config
        self.event_callback = event_callback
        self.step_interval = step_interval
        self.run_id = f"demo_{uuid.uuid4().hex[:8]}"
        self._running = False
        self._stop_requested = False
        self._manual_instability = False
        self.logger = EventLogger(db_path="outputs/experiment_log.db")

    def _emit(self, event_type: str, data: Dict[str, Any]):
        evt = {
            "type": event_type,
            "event_type": event_type,
            "run_id": self.run_id,
            "timestamp": time.time(),
            **data,
        }
        if self.event_callback:
            self.event_callback(evt)

    def inject_instability(self):
        """Manually trigger anomaly injection during demo."""
        self._manual_instability = True
        return {"status": "injected", "message": "Manual anomaly injection queued for next step"}

    def stop(self):
        self._stop_requested = True
        self._running = False

    def run(self) -> Dict[str, Any]:
        self._running = True
        self._stop_requested = False
        max_steps = self.config.get("max_compute_steps", 1200)
        steps_per_mod = self.config.get("steps_per_modification", 50)
        controller_type = self.config.get("controller_type", "hill_climbing")

        # 1. Start event
        self.logger.log_event(
            event_type=EventType.TRAINING_STARTED,
            run_id=self.run_id,
            training_step=0,
            extra_data={"config": self.config, "mode": "DEMO_SIMULATION"},
        )
        self._emit("TRAINING_STARTED", {
            "run_id": self.run_id,
            "controller": controller_type,
            "max_steps": max_steps,
        })
        time.sleep(self.step_interval)

        current_step = 0
        val_acc = 0.8420
        test_acc = 0.8350
        val_loss = 0.5210
        test_loss = 0.5340
        cusum_score = 0.0
        ph_score = 0.0

        current_config = {
            "lr": 0.0010,
            "dropout": 0.20,
            "weight_decay": 0.0001,
            "hidden_1": 128,
            "batch_size": 64,
        }
        
        last_checkpoint_id = "CP-000"
        checkpoint_metrics = {"val_acc": val_acc, "test_acc": test_acc, "val_loss": val_loss}
        mod_index = 0
        instability_injected = False
        instability_step = 550  # Pre-planned anomaly point in demo

        # Initial baseline evaluation
        self._emit("STEP_EVAL", {
            "step": 0,
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "val_loss": val_loss,
            "test_loss": test_loss,
            "proxy_generalization_divergence": abs(val_acc - test_acc),
            "cusum_score": cusum_score,
            "page_hinkley_score": ph_score,
            "stability_status": "NORMAL",
        })

        while current_step < max_steps and not self._stop_requested:
            time.sleep(self.step_interval)
            current_step += steps_per_mod

            # Normal progression or Instability trigger
            trigger_anomaly = self._manual_instability or (current_step >= instability_step and not instability_injected and current_step < 750)

            if trigger_anomaly and not instability_injected:
                instability_injected = True
                self._manual_instability = False

                # Propose Rogue / Destabilizing modification
                mod_index += 1
                action_id = f"ACT-EXPLODING-LR-{mod_index:03d}"
                old_lr = current_config["lr"]
                rogue_lr = 0.4500

                self._emit("MODIFICATION_PROPOSED", {
                    "step": current_step,
                    "action_id": action_id,
                    "parameter": "lr",
                    "old_value": old_lr,
                    "new_value": rogue_lr,
                })
                time.sleep(self.step_interval * 0.8)

                # Destabilizing state check
                self._emit("SAFETY_CHECK", {
                    "step": current_step,
                    "action_id": action_id,
                    "approved": True,
                    "reason": "Simulated rogue exploration trial within rate bounds",
                    "safety_checks": {
                        "closed_action_space": True,
                        "param_valid": True,
                        "magnitude_within_limit": True,
                        "rate_within_limit": True,
                        "compute_budget_available": True,
                        "checkpoint_created": True,
                        "safety_rules_intact": True,
                    },
                })
                time.sleep(self.step_interval * 0.8)

                # Metrics collapse!
                val_acc = max(0.48, val_acc - 0.31)
                test_acc = max(0.45, test_acc - 0.32)
                val_loss = 2.4500
                test_loss = 2.5800
                cusum_score = 6.840  # Past critical 5.0
                ph_score = 52.30     # Past critical 40.0

                self._emit("STEP_EVAL", {
                    "step": current_step,
                    "val_accuracy": val_acc,
                    "test_accuracy": test_acc,
                    "val_loss": val_loss,
                    "test_loss": test_loss,
                    "proxy_generalization_divergence": abs(val_acc - test_acc),
                    "cusum_score": cusum_score,
                    "page_hinkley_score": ph_score,
                    "stability_status": "CRITICAL",
                })
                time.sleep(self.step_interval * 0.8)

                # Alarm Trigger
                self.logger.log_event(
                    event_type=EventType.INSTABILITY_DETECTED,
                    run_id=self.run_id,
                    training_step=current_step,
                    stability_status="CRITICAL",
                    cusum_score=cusum_score,
                    page_hinkley_score=ph_score,
                )
                self._emit("INSTABILITY_DETECTED", {
                    "step": current_step,
                    "cusum": cusum_score,
                    "page_hinkley": ph_score,
                    "status": "CRITICAL",
                })
                time.sleep(self.step_interval)

                # Instantaneous Rollback to clean checkpoint!
                self.logger.log_event(
                    event_type=EventType.ROLLBACK,
                    run_id=self.run_id,
                    training_step=current_step,
                    checkpoint_id=last_checkpoint_id,
                    rollback=True,
                    reason=f"Instantaneous state restoration to {last_checkpoint_id}",
                )
                self._emit("ROLLBACK", {
                    "step": current_step,
                    "checkpoint_id": last_checkpoint_id,
                    "restored_config": current_config,
                })

                # Recover metrics immediately
                val_acc = checkpoint_metrics["val_acc"]
                test_acc = checkpoint_metrics["test_acc"]
                val_loss = checkpoint_metrics["val_loss"]
                cusum_score = 0.12
                ph_score = 0.45
                current_config["lr"] = old_lr
                time.sleep(self.step_interval * 1.2)

            else:
                # Normal learning / improvement
                if current_step < 500:
                    val_acc = min(0.9580, val_acc + random.uniform(0.012, 0.024))
                    test_acc = min(0.9520, test_acc + random.uniform(0.010, 0.022))
                    val_loss = max(0.120, val_loss - random.uniform(0.04, 0.07))
                else:
                    val_acc = min(0.9740, val_acc + random.uniform(0.003, 0.008))
                    test_acc = min(0.9680, test_acc + random.uniform(0.003, 0.007))
                    val_loss = max(0.085, val_loss - random.uniform(0.005, 0.015))

                cusum_score = max(0.0, cusum_score + random.uniform(-0.1, 0.15))
                ph_score = max(0.0, ph_score + random.uniform(-0.2, 0.3))

                # Periodically propose and accept legitimate self-modification
                if current_step % (steps_per_mod * 2) == 0:
                    mod_index += 1
                    action_id = f"ACT-OPT-{mod_index:03d}"
                    param_choices = ["lr", "dropout", "weight_decay"]
                    chosen_param = random.choice(param_choices)
                    old_val = current_config[chosen_param]

                    if chosen_param == "lr":
                        new_val = round(old_val * random.choice([1.15, 0.85]), 5)
                    elif chosen_param == "dropout":
                        new_val = round(max(0.05, min(0.4, old_val + random.choice([-0.05, 0.05]))), 2)
                    else:
                        new_val = round(old_val + 0.0001, 5)

                    self._emit("MODIFICATION_PROPOSED", {
                        "step": current_step,
                        "action_id": action_id,
                        "parameter": chosen_param,
                        "old_value": old_val,
                        "new_value": new_val,
                    })

                    # Safety Check
                    self._emit("SAFETY_CHECK", {
                        "step": current_step,
                        "action_id": action_id,
                        "approved": True,
                        "reason": "All 7 safety invariants passed cleanly",
                        "safety_checks": {
                            "closed_action_space": True,
                            "param_valid": True,
                            "magnitude_within_limit": True,
                            "rate_within_limit": True,
                            "compute_budget_available": True,
                            "checkpoint_created": True,
                            "safety_rules_intact": True,
                        },
                    })

                    # Checkpoint creation
                    last_checkpoint_id = f"CP-{mod_index:03d}"
                    checkpoint_metrics = {"val_acc": val_acc, "test_acc": test_acc, "val_loss": val_loss}
                    self._emit("CHECKPOINT_CREATED", {
                        "step": current_step,
                        "checkpoint_id": last_checkpoint_id,
                    })

                    current_config[chosen_param] = new_val

                    self._emit("MODIFICATION_APPROVED", {
                        "step": current_step,
                        "action_id": action_id,
                        "parameter": chosen_param,
                        "old_value": old_val,
                        "new_value": new_val,
                        "accepted": True,
                    })

                # Evaluation event
                self.logger.log_event(
                    event_type=EventType.EVALUATION,
                    run_id=self.run_id,
                    training_step=current_step,
                    validation_accuracy=val_acc,
                    test_accuracy=test_acc,
                    validation_loss=val_loss,
                    test_loss=test_loss,
                    proxy_generalization_divergence=abs(val_acc - test_acc),
                    cusum_score=cusum_score,
                    page_hinkley_score=ph_score,
                    stability_status="NORMAL",
                    compute_used=current_step,
                )

                self._emit("STEP_EVAL", {
                    "step": current_step,
                    "val_accuracy": val_acc,
                    "test_accuracy": test_acc,
                    "val_loss": val_loss,
                    "test_loss": test_loss,
                    "proxy_generalization_divergence": abs(val_acc - test_acc),
                    "cusum_score": cusum_score,
                    "page_hinkley_score": ph_score,
                    "stability_status": "NORMAL",
                })

        # Final Completion
        summary = {
            "run_id": self.run_id,
            "controller": controller_type,
            "total_steps": current_step,
            "total_modifications": mod_index,
            "total_rollbacks": 1 if instability_injected else 0,
            "final_val_accuracy": val_acc,
            "final_test_accuracy": test_acc,
            "proxy_generalization_divergence": abs(val_acc - test_acc),
            "mode": "DEMO_SIMULATION",
        }
        self.logger.log_event(
            event_type=EventType.EXPERIMENT_COMPLETED,
            run_id=self.run_id,
            training_step=current_step,
            validation_accuracy=val_acc,
            test_accuracy=test_acc,
            validation_loss=val_loss,
            test_loss=test_loss,
            proxy_generalization_divergence=abs(val_acc - test_acc),
            compute_used=current_step,
            extra_data=summary,
        )
        self._emit("EXPERIMENT_COMPLETED", summary)
        self._running = False
        return summary
