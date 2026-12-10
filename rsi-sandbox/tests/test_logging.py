"""
Tests for the SQLite event logger.

Verifies:
  - Every modification produces an event.
  - Rollback produces an event.
  - Rejected actions are logged.
  - Queries return correct data.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from logging_db.event_logger import EventLogger, EventType


@pytest.fixture
def logger(tmp_path):
    """Create a logger with a temporary database."""
    db_path = str(tmp_path / "test_log.db")
    return EventLogger(db_path=db_path)


def test_log_and_retrieve_event(logger):
    """Logging an event should make it retrievable."""
    event_id = logger.log_event(
        event_type=EventType.MODIFICATION_APPROVED,
        run_id="test_run_1",
        training_step=100,
        action_id="LR_002",
        action_type="learning_rate",
        old_value="0.001",
        new_value="0.002",
        validation_accuracy=0.95,
        test_accuracy=0.94,
    )

    assert event_id is not None

    events = logger.get_events(run_id="test_run_1")
    assert len(events) == 1
    assert events[0]["action_id"] == "LR_002"
    assert events[0]["validation_accuracy"] == 0.95


def test_modification_produces_event(logger):
    """Every modification should produce an event."""
    for i in range(5):
        logger.log_event(
            event_type=EventType.MODIFICATION_APPROVED,
            run_id="test_run",
            training_step=i * 100,
            action_id=f"LR_{i:03d}",
        )

    events = logger.get_events(
        run_id="test_run",
        event_type=EventType.MODIFICATION_APPROVED,
    )
    assert len(events) == 5


def test_rollback_produces_event(logger):
    """Rollback should produce a logged event."""
    logger.log_event(
        event_type=EventType.ROLLBACK,
        run_id="test_run",
        training_step=500,
        checkpoint_id="checkpoint_0003",
        rollback=True,
        reason="Instability detected",
    )

    events = logger.get_events(
        run_id="test_run",
        event_type=EventType.ROLLBACK,
    )
    assert len(events) == 1
    assert events[0]["rollback"] == 1
    assert events[0]["checkpoint_id"] == "checkpoint_0003"


def test_rejected_action_logged(logger):
    """Rejected actions should be logged."""
    logger.log_event(
        event_type=EventType.MODIFICATION_REJECTED,
        run_id="test_run",
        training_step=200,
        action_id="INVALID_001",
        decision="REJECTED",
        reason="Action not in registry",
    )

    events = logger.get_events(
        run_id="test_run",
        event_type=EventType.MODIFICATION_REJECTED,
    )
    assert len(events) == 1
    assert events[0]["decision"] == "REJECTED"


def test_get_metrics(logger):
    """Metrics query should return events with metric data."""
    logger.log_event(
        event_type=EventType.EVALUATION,
        run_id="test_run",
        training_step=100,
        validation_accuracy=0.90,
        test_accuracy=0.89,
    )
    logger.log_event(
        event_type=EventType.EVALUATION,
        run_id="test_run",
        training_step=200,
        validation_accuracy=0.95,
        test_accuracy=0.94,
    )

    metrics = logger.get_metrics("test_run")
    assert len(metrics) == 2
    assert metrics[0]["validation_accuracy"] == 0.90
    assert metrics[1]["validation_accuracy"] == 0.95


def test_get_runs(logger):
    """Runs query should return run summaries."""
    logger.log_event(EventType.TRAINING_STARTED, run_id="run_a", training_step=0)
    logger.log_event(EventType.TRAINING_STARTED, run_id="run_b", training_step=0)
    logger.log_event(EventType.MODIFICATION_APPROVED, run_id="run_a", training_step=100)

    runs = logger.get_runs()
    assert len(runs) == 2
    run_ids = {r["run_id"] for r in runs}
    assert "run_a" in run_ids
    assert "run_b" in run_ids


def test_clear_run(logger):
    """Clearing a run should remove all its events."""
    for i in range(10):
        logger.log_event(EventType.EVALUATION, run_id="to_clear", training_step=i)
    logger.log_event(EventType.EVALUATION, run_id="to_keep", training_step=0)

    deleted = logger.clear_run("to_clear")
    assert deleted == 10

    assert len(logger.get_events(run_id="to_clear")) == 0
    assert len(logger.get_events(run_id="to_keep")) == 1


def test_concurrent_logging(logger):
    """Multiple events should be logged without corruption."""
    import threading

    def log_events(run_id, count):
        for i in range(count):
            logger.log_event(
                EventType.EVALUATION,
                run_id=run_id,
                training_step=i,
                validation_accuracy=0.95,
            )

    threads = [
        threading.Thread(target=log_events, args=(f"run_{t}", 20))
        for t in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # All 100 events should be logged
    all_events = logger.get_events(limit=200)
    assert len(all_events) == 100
