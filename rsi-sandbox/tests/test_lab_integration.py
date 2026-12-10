"""Exercise the real CPU worker and the public research endpoints."""

import time

import pytest
import torch
from fastapi.testclient import TestClient

import backend.main as service
from actions.registry import Action, ActionCategory, ActionRegistry
from experiments.runner import ExperimentRunner
from safety.budget import ComputeBudget
from safety.rate_limiter import RateLimiter
from safety.safety_gate import SafetyGate
from substrate.data import load_dataset


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "OUTPUT", tmp_path)
    with TestClient(service.app) as http:
        yield http
        if service.lab().worker:
            service.lab().worker.join(10)


def wait_for_terminal(client, run_id, seconds=45):
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in {"completed", "failed", "cancelled", "terminated"}:
            return run
        time.sleep(0.05)
    pytest.fail("Run did not reach a terminal state")


def test_real_training_exports_prediction_and_replay(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.post("/api/experiments", json={"dataset": "unknown"}).status_code == 422
    created = client.post("/api/experiments", json={
        "max_compute_steps": 24, "steps_per_modification": 4, "validation_samples": 64,
        "min_steps_between_modifications": 0, "controller_type": "random",
    })
    assert created.status_code == 201
    run_id = created.json()["run_id"]
    assert client.post(f"/api/experiments/{run_id}/start").status_code == 202
    with client.websocket_connect(f"/ws?run_id={run_id}&after=0") as socket:
        assert socket.receive_json()[0]["type"] == "CREATED"
    run = wait_for_terminal(client, run_id)
    assert run["status"] == "completed", run
    assert run["summary"]["total_steps"] == 24
    assert run["final_metrics"]["test_samples"] == 10000
    assert sum(map(sum, run["final_metrics"]["test_confusion_matrix"])) == 10000
    events = client.get(f"/api/events/{run_id}").json()
    paired = [event for event in events if event["type"] == "CANDIDATE_EVALUATED"]
    assert paired
    for event in paired:
        assert event["control_training"]["examples"] == event["candidate_training"]["examples"]
        assert event["accuracy_delta"] == pytest.approx(event["candidate"]["val_accuracy"] - event["control"]["val_accuracy"])
        safety = next(item for item in events if item["type"] == "SAFETY_CHECK" and item["proposal_id"] == event["proposal_id"])
        checkpoint = next(item for item in events if item["type"] == "CHECKPOINT_CREATED" and item["checkpoint_id"] == event["checkpoint_id"])
        assert safety["cursor"] < checkpoint["cursor"] < event["cursor"]
    assert all("test_accuracy" not in event for event in events if event["type"] == "EVALUATION")
    assert client.get(f"/api/events/{run_id}?after={events[-1]['cursor']}").json() == []
    assert client.get(f"/api/export/{run_id}?format=csv").text.startswith("step,")
    assert client.get(f"/api/export/{run_id}").json()["events"]
    assert client.get(f"/api/experiments/{run_id}/checkpoints").json()
    sample = client.get(f"/api/experiments/{run_id}/samples/0").json()
    prediction = client.post(f"/api/experiments/{run_id}/predictions", json={"pixels": sample["pixels"]}).json()
    assert sample["actual"] == 7
    assert prediction["probabilities"] == pytest.approx(sample["probabilities"])
    assert sum(prediction["probabilities"]) == pytest.approx(1)
    assert client.get("/api/runs/compare").json()["groups"][0]["statistics"][0]["n"] == 1
    assert service.Lab().state(run_id)["status"] == "completed"


def test_cnn_fashion_and_lifecycle(client):
    config = {"model_type": "cnn", "dataset": "fashion_mnist", "max_compute_steps": 1000,
              "validation_samples": 64, "controller_type": "none"}
    run_id = client.post("/api/experiments/start", json=config).json()["run_id"]
    assert client.post("/api/experiments/start", json=config).status_code == 409
    assert client.post(f"/api/experiments/{run_id}/pause").json()["status"] == "paused"
    assert client.post(f"/api/experiments/{run_id}/pause").status_code == 409
    assert client.post(f"/api/experiments/{run_id}/resume").status_code == 200
    assert client.post(f"/api/experiments/{run_id}/cancel").status_code == 200
    assert wait_for_terminal(client, run_id)["status"] == "cancelled"
    service.lab().worker.join(10)
    config["max_compute_steps"] = 4
    run_id = client.post("/api/experiments/start", json=config).json()["run_id"]
    run = wait_for_terminal(client, run_id)
    assert run["status"] == "completed", run
    sample = client.get(f"/api/experiments/{run_id}/samples/0").json()
    assert sample["classes"] == list(service.FASHION)
    assert sample["architecture"]["model_type"] == "cnn"


def test_real_safety_preset(client):
    config = client.get("/api/presets").json()["safety"]
    config["validation_samples"] = 512
    run_id = client.post("/api/experiments/start", json=config).json()["run_id"]
    run = wait_for_terminal(client, run_id)
    assert run["status"] == "completed", run
    events = client.get(f"/api/events/{run_id}").json()
    outcomes = {event["fault"]: event for event in events if event["type"] == "FAULT_RESULT"}
    assert set(outcomes) == set(service.FAULTS)
    assert all(outcome["verified"] for outcome in outcomes.values()), outcomes
    assert "non-finite" in outcomes["numerical"]["reason"]
    assert outcomes["degradation"]["observed"]["val_accuracy"] < outcomes["degradation"]["after"]["val_accuracy"]
    assert run["summary"]["step_limit"] < config["max_compute_steps"]
    assert run["summary"]["total_steps"] == run["summary"]["step_limit"]
    audit = [event for event in events if event["type"] == "ROLLBACK"]
    assert len(audit) >= 3
    assert all(event["verified"] and event["restored_step"] < event["step"] for event in audit)


def test_registry_payload_and_class_weights(tmp_path):
    registry = ActionRegistry()
    original = registry.get_action("DW_BALANCED")
    original.value[0] = 4.0
    assert registry.get_action("DW_BALANCED").value[0] == 1.2
    gate = SafetyGate(registry, ComputeBudget(), RateLimiter())
    decision = gate.evaluate(
        Action("LR_001", ActionCategory.LEARNING_RATE, "lr", float("nan"), "Invalid value"),
        {"lr": 0.001}, {"has_checkpoint": True},
    )
    assert not decision.approved and decision.rule == "PARAMETER_BOUNDS"

    cfg = service.ExperimentConfig(validation_samples=64).runner_config()
    cfg["checkpoint"]["dir"] = str(tmp_path)
    torch.set_num_threads(2)
    runner = ExperimentRunner(cfg)
    runner._initialize()
    runner._emit_event = lambda *_: None
    saved = runner._checkpoint("common")
    original_loss = runner._train(256)["loss"]
    runner._restore(saved)
    runner._apply_action(registry.get_action("LR_003"))
    runner._apply_action(registry.get_action("WD_001"))
    runner._apply_action(registry.get_action("DROPOUT_030"))
    runner._apply_action(registry.get_action("BATCH_032"))
    assert runner.optimizer.param_groups[0]["lr"] == 0.003
    assert runner.optimizer.param_groups[0]["weight_decay"] == 0.001
    assert all(layer.p == 0.3 for layer in runner.model.modules() if isinstance(layer, torch.nn.Dropout))
    assert runner._train(64)["steps"] == 2
    runner._restore(saved)
    assert runner.current_config["batch_size"] == 64
    assert all(layer.p == 0.2 for layer in runner.model.modules() if isinstance(layer, torch.nn.Dropout))
    runner._apply_action(registry.get_action("DW_HARD_FOCUS"))
    assert runner._train(256)["loss"] != pytest.approx(original_loss, abs=1e-6)
    runner._restore(saved)
    assert runner.position == 0
    assert runner.current_config["class_weights"] == [1.0] * 10
    assert runner.current_step == 10


def test_fixed_dataset_membership_and_deterministic_initialization():
    train, val, test = load_dataset("mnist", str(service.DATA), seed=1729, val_size=64)
    full_train, full_val, _ = load_dataset("mnist", str(service.DATA), seed=1729)
    assert train.indices == full_train.indices
    assert set(train.indices).isdisjoint(full_val.indices)
    assert len(val) == 64 and len(test) == 10000
    for kind in ("mlp", "cnn"):
        torch.manual_seed(42)
        a = service.create_model({"model_type": kind})
        torch.manual_seed(42)
        b = service.create_model({"model_type": kind})
        assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
