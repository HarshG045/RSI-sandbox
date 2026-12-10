"""Research cohorts, matched detector trials, and crash recovery on the real CPU worker."""

import subprocess
import sys
import time

import pytest

from tests.test_lab_integration import client, wait_for_terminal


def wait_study(client, study_id):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        result = client.get(f"/api/studies/{study_id}").json()
        if result["status"] != "running":
            return result
        time.sleep(0.05)
    pytest.fail("Study did not finish")


def test_matched_example_study_preserves_reference_and_paired_evidence(client):
    reference = client.get("/api/research/reference").json()
    response = client.post("/api/studies", json={
        "arms": ["static", "scheduled", "shadow", "adaptive"],
        "budget_unit": "examples", "budget": 1025, "trial_steps": 4,
        "seeds": [42], "validation_samples": 64,
    })
    assert response.status_code == 202, response.text
    study_id = response.json()["id"]
    assert client.post("/api/experiments/start", json={}).status_code == 409
    study = wait_study(client, study_id)
    assert study["status"] == "completed"
    assert client.get("/api/studies").json()[0]["id"] == study_id
    assert len(study["manifest"]["source_sha256"]) == 64
    assert {row["summary"]["examples_seen"] for row in study["runs"]} == {1025}
    assert {row["status"] for row in study["runs"]} == {"completed"}
    assert len({row["summary"]["split_fingerprints"]["validation"] for row in study["runs"]}) == 1
    assert all(item["counts"]["completed"] == 1 and item["pairs"] == 1 for item in study["statistics"])
    shadow = next(row for row in study["runs"] if row["arm"] == "shadow")
    assert shadow["summary"]["discarded_examples"] > 0
    events = client.get(f"/api/events/{shadow['run_id']}").json()
    paired = [event for event in events if event["type"] == "SHADOW_EVALUATED"]
    assert paired and all(event["accuracy_delta"] == 0.0 and event["loss_delta"] == 0.0 for event in paired)
    assert client.get("/api/runs/compare").json()["groups"] == []
    assert client.get("/api/research/reference").json() == reference


def test_detector_study_records_ground_truth_after_clean_observation(client):
    response = client.post("/api/studies", json={
        "mode": "faults", "arms": ["clean", "labels_60", "lr_spike"], "budget": 45,
        "trial_steps": 6, "seeds": [42], "validation_samples": 256,
    })
    assert response.status_code == 202, response.text
    study = wait_study(client, response.json()["id"])
    assert {row["status"] for row in study["runs"]} == {"completed"}
    for row in study["runs"]:
        measured = row["summary"]["fault_measurement"]
        assert measured["observations"] >= 2
        events = client.get(f"/api/events/{row['run_id']}").json()
        phases = [item for item in events if item["type"] in {"FAULT_APPLIED", "FAULT_MEASUREMENT"}]
        assert phases[0]["type"] == "FAULT_MEASUREMENT"
        if row["arm"] == "clean":
            assert not any(item["type"] == "FAULT_APPLIED" for item in phases)
            assert sum(measured["clean_alarm_counts"].values()) == 0
        else:
            marker = next(item for item in phases if item["type"] == "FAULT_APPLIED")
            assert marker["step"] == measured["onset_step"]
            assert measured["fault_observations"] >= 1
            for hit in measured["first_alarm"].values():
                assert hit["delay_steps"] == hit["step"] - marker["step"]
                assert hit["delay_seconds"] >= 0
    assert {key for row in study["statistics"] for key in row["detectors"]} == {
        "direct", "cusum", "page_hinkley", "combined",
    }


def test_wall_budget_yields_final_metrics_and_cancel_preserves_queued_cells(client):
    response = client.post("/api/studies", json={
        "arms": ["static", "shadow"], "budget_unit": "seconds", "budget": 0.25,
        "trial_steps": 4, "seeds": [42], "validation_samples": 64,
    })
    assert response.status_code == 202, response.text
    result = wait_study(client, response.json()["id"])
    assert all(row["summary"]["training_seconds"] >= 0.25 for row in result["runs"])
    assert all(row["summary"]["final_test_accuracy"] is not None for row in result["runs"])
    response = client.post("/api/studies", json={
        "arms": ["static", "adaptive"], "budget": 900, "seeds": [42, 137], "validation_samples": 64,
    })
    study_id = response.json()["id"]
    assert client.post(f"/api/studies/{study_id}/cancel").status_code == 200
    cancelled = wait_study(client, study_id)
    assert cancelled["status"] == "cancelled"
    assert any(row["status"] == "pending" for row in cancelled["runs"])


def test_numerical_failure_keeps_verified_control_and_reports_calibration(client):
    response = client.post("/api/experiments/start", json={
        "faults": ["numerical"], "controller_type": "none", "max_compute_steps": 30,
        "steps_per_modification": 5, "validation_samples": 64,
    })
    run_id = response.json()["run_id"]
    result = wait_for_terminal(client, run_id)
    assert result["status"] == "completed"
    events = client.get(f"/api/events/{run_id}").json()
    control = next(event for event in events if event["type"] == "CHECKPOINT_CREATED" and event["role"] == "control")
    rollback = next(event for event in events if event["type"] == "ROLLBACK")
    assert rollback["checkpoint_id"] == control["checkpoint_id"]
    assert rollback["verified"] and rollback["step"] == 11 and rollback["restored_step"] == 10
    assert result["summary"]["total_steps"] == 30
    assert result["summary"]["discarded_examples"] == 64
    final = result["final_metrics"]
    assert sum(item["count"] for item in final["test_calibration_bins"]) == final["test_samples"]
    assert 0 <= final["test_calibration_error"] <= 1


def test_promotion_requires_objective_gain_on_disjoint_confirmation_examples(client):
    assert client.post("/api/experiments", json={"validation_samples": 10000, "confirmation_samples": 64}).status_code == 422
    response = client.post("/api/experiments/start", json={
        "controller_type": "random", "confirmation_samples": 96, "minimum_gain": 0.05,
        "max_compute_steps": 40, "steps_per_modification": 4, "min_steps_between_modifications": 0,
        "validation_samples": 64,
    })
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    result = wait_for_terminal(client, run_id)
    assert result["status"] == "completed"
    assert result["summary"]["split_sizes"]["validation"] == 64
    assert result["summary"]["split_sizes"]["confirmation"] == 96
    events = client.get(f"/api/events/{run_id}").json()
    evaluated = [event for event in events if event["type"] == "CANDIDATE_EVALUATED"]
    assert evaluated
    for event in evaluated:
        check = event["confirmation"]
        assert check["gain"] == pytest.approx(check["candidate"]["val_accuracy"] - check["control"]["val_accuracy"])
        assert event["paired_correctness"]["examples"] == 64
        assert check["promotable"] == (check["gain"] >= 0.05)
        if event["accepted"]:
            assert check["promotable"] and event["objective_gain"] >= 0.05


def test_real_process_exit_resumes_same_run_and_keeps_charged_work(client, tmp_path):
    response = client.post("/api/experiments", json={
        "restartable": True, "controller_type": "adaptive", "max_compute_steps": 50,
        "steps_per_modification": 4, "min_steps_between_modifications": 0, "validation_samples": 64,
    })
    run_id = response.json()["run_id"]
    process = subprocess.run([sys.executable, "-B", "-c", """
import os, sys
from pathlib import Path
import torch
import backend.main as service
from experiments.runner import ExperimentRunner

service.OUTPUT = Path(sys.argv[1])
lab = service.Lab()
run_id = sys.argv[2]
config = service.ExperimentConfig(**lab.state(run_id)['config']).runner_config()
torch.set_num_threads(2)
lab.append(run_id, 'QUEUED')
def terminate_after_trial_update(event):
    if event['type'] == 'MODIFICATION_APPLIED':
        terminate_after_trial_update.candidate = True
    if event['type'] == 'UPDATE_STARTED' and getattr(terminate_after_trial_update, 'candidate', False):
        os._exit(37)
ExperimentRunner(config, event_callback=terminate_after_trial_update, run_id=run_id).run()
""", str(tmp_path), run_id], capture_output=True, text=True, timeout=45)
    assert process.returncode == 37, process.stderr
    interrupted = client.get(f"/api/runs/{run_id}").json()
    assert interrupted["status"] == "interrupted" and interrupted["restart_available"]
    assert client.post(f"/api/experiments/{run_id}/restart").status_code == 202
    result = wait_for_terminal(client, run_id)
    assert result["status"] == "completed", result
    assert result["summary"]["total_steps"] == 50
    events = client.get(f"/api/events/{run_id}").json()
    started = [event["step"] for event in events if event["type"] == "UPDATE_STARTED"]
    restarted = next(event for event in events if event["type"] == "RESTARTED")
    assert started == list(range(1, 51))
    assert restarted["charged_updates_since_boundary"] > 0
    assert result["summary"]["discarded_examples"] >= restarted["charged_updates_since_boundary"] * 64
    assert any(event["type"] == "RECOVERY_DISCARDED_TRIAL" for event in events)

