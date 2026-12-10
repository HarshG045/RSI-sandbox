"""
SQLite event logger for the self-modification sandbox.

Every important event is logged to a structured SQLite database.
This database is the single source of truth for the dashboard
and research outputs.

Events include:
  - TRAINING_STARTED / TRAINING_COMPLETED
  - MODIFICATION_PROPOSED / APPROVED / REJECTED
  - CHECKPOINT_CREATED
  - INSTABILITY_WARNING / INSTABILITY_DETECTED
  - ROLLBACK
  - EXPERIMENT_COMPLETED
"""

import os
import json
import time
import uuid
import sqlite3
import threading
from typing import Dict, Any, Optional, List
from enum import Enum


class EventType(Enum):
    """Types of events that can be logged."""
    TRAINING_STARTED = "TRAINING_STARTED"
    TRAINING_COMPLETED = "TRAINING_COMPLETED"
    MODIFICATION_PROPOSED = "MODIFICATION_PROPOSED"
    MODIFICATION_APPROVED = "MODIFICATION_APPROVED"
    MODIFICATION_REJECTED = "MODIFICATION_REJECTED"
    CHECKPOINT_CREATED = "CHECKPOINT_CREATED"
    INSTABILITY_WARNING = "INSTABILITY_WARNING"
    INSTABILITY_DETECTED = "INSTABILITY_DETECTED"
    ROLLBACK = "ROLLBACK"
    EXPERIMENT_COMPLETED = "EXPERIMENT_COMPLETED"
    EVALUATION = "EVALUATION"


# Schema for the events table
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    run_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    training_step INTEGER,
    action_id TEXT,
    action_type TEXT,
    old_value TEXT,
    new_value TEXT,
    validation_accuracy REAL,
    test_accuracy REAL,
    validation_loss REAL,
    test_loss REAL,
    proxy_generalization_divergence REAL,
    cusum_score REAL,
    page_hinkley_score REAL,
    stability_status TEXT,
    compute_used INTEGER,
    checkpoint_id TEXT,
    decision TEXT,
    rollback INTEGER DEFAULT 0,
    reason TEXT,
    extra_data TEXT
);
"""

_CREATE_INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_events_run_id ON events(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);",
    "CREATE INDEX IF NOT EXISTS idx_events_step ON events(training_step);",
    "CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);",
]


class EventLogger:
    """
    Thread-safe SQLite event logger.

    Uses WAL mode for concurrent read access by the dashboard
    while the experiment runner writes.
    """

    def __init__(self, db_path: str = "outputs/experiment_log.db"):
        """
        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = db_path
        self._lock = threading.Lock()

        # Ensure directory exists
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)

        # Initialize database
        self._init_db()

    def _init_db(self) -> None:
        """Create tables and indices if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(_CREATE_TABLE_SQL)
            for idx_sql in _CREATE_INDEX_SQL:
                conn.execute(idx_sql)
            conn.commit()
        finally:
            conn.close()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a new connection (SQLite connections are not thread-safe)."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def log_event(
        self,
        event_type: EventType,
        run_id: str,
        training_step: Optional[int] = None,
        action_id: Optional[str] = None,
        action_type: Optional[str] = None,
        old_value: Optional[str] = None,
        new_value: Optional[str] = None,
        validation_accuracy: Optional[float] = None,
        test_accuracy: Optional[float] = None,
        validation_loss: Optional[float] = None,
        test_loss: Optional[float] = None,
        proxy_generalization_divergence: Optional[float] = None,
        cusum_score: Optional[float] = None,
        page_hinkley_score: Optional[float] = None,
        stability_status: Optional[str] = None,
        compute_used: Optional[int] = None,
        checkpoint_id: Optional[str] = None,
        decision: Optional[str] = None,
        rollback: bool = False,
        reason: Optional[str] = None,
        extra_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Log a structured event to the database.

        Args:
            event_type: Type of event.
            run_id: Experiment run identifier.
            ... (all other fields are optional)

        Returns:
            event_id: UUID of the logged event.
        """
        event_id = str(uuid.uuid4())
        timestamp = time.time()

        extra_json = json.dumps(extra_data) if extra_data else None

        sql = """
        INSERT INTO events (
            event_id, timestamp, run_id, event_type,
            training_step, action_id, action_type,
            old_value, new_value,
            validation_accuracy, test_accuracy,
            validation_loss, test_loss,
            proxy_generalization_divergence,
            cusum_score, page_hinkley_score,
            stability_status, compute_used,
            checkpoint_id, decision, rollback, reason,
            extra_data
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        params = (
            event_id, timestamp, run_id, event_type.value if isinstance(event_type, EventType) else event_type,
            training_step, action_id, action_type,
            old_value, new_value,
            validation_accuracy, test_accuracy,
            validation_loss, test_loss,
            proxy_generalization_divergence,
            cusum_score, page_hinkley_score,
            stability_status, compute_used,
            checkpoint_id, decision, 1 if rollback else 0, reason,
            extra_json,
        )

        with self._lock:
            conn = self._get_connection()
            try:
                conn.execute(sql, params)
                conn.commit()
            finally:
                conn.close()

        return event_id

    def get_events(
        self,
        run_id: Optional[str] = None,
        event_type: Optional[EventType] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """
        Query events with optional filters.

        Args:
            run_id: Filter by run ID.
            event_type: Filter by event type.
            limit: Maximum number of events to return.

        Returns:
            List of event dictionaries.
        """
        conditions = []
        params = []

        if run_id:
            conditions.append("run_id = ?")
            params.append(run_id)

        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type.value)

        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT * FROM events{where} ORDER BY timestamp ASC LIMIT ?"
        params.append(limit)

        conn = self._get_connection()
        try:
            cursor = conn.execute(sql, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_metrics(self, run_id: str) -> List[Dict[str, Any]]:
        """
        Get performance metrics timeline for a run.

        Returns events that have metric data (evaluations, modifications).
        """
        sql = """
        SELECT timestamp, training_step, event_type,
               validation_accuracy, test_accuracy,
               validation_loss, test_loss,
               proxy_generalization_divergence,
               action_id, decision
        FROM events
        WHERE run_id = ? AND (
            validation_accuracy IS NOT NULL
            OR test_accuracy IS NOT NULL
        )
        ORDER BY timestamp ASC
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(sql, (run_id,))
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_stability(self, run_id: str) -> List[Dict[str, Any]]:
        """Get stability detection events for a run."""
        sql = """
        SELECT timestamp, training_step, event_type,
               cusum_score, page_hinkley_score,
               stability_status, action_id, extra_data
        FROM events
        WHERE run_id = ? AND (
            cusum_score IS NOT NULL
            OR page_hinkley_score IS NOT NULL
            OR stability_status IS NOT NULL
        )
        ORDER BY timestamp ASC
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(sql, (run_id,))
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_runs(self) -> List[Dict[str, Any]]:
        """Get summary of all experiment runs."""
        sql = """
        SELECT
            run_id,
            MIN(timestamp) as start_time,
            MAX(timestamp) as end_time,
            COUNT(*) as total_events,
            SUM(CASE WHEN event_type = 'MODIFICATION_APPROVED' THEN 1 ELSE 0 END) as approved_mods,
            SUM(CASE WHEN event_type = 'MODIFICATION_REJECTED' THEN 1 ELSE 0 END) as rejected_mods,
            SUM(CASE WHEN event_type = 'ROLLBACK' THEN 1 ELSE 0 END) as rollbacks,
            MAX(validation_accuracy) as best_val_accuracy,
            MAX(test_accuracy) as best_test_accuracy
        FROM events
        GROUP BY run_id
        ORDER BY start_time DESC
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(sql)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_run_summary(self, run_id: str) -> Dict[str, Any]:
        """Get detailed summary for a specific run."""
        events = self.get_events(run_id=run_id)
        if not events:
            return {"run_id": run_id, "status": "not_found"}

        metrics = self.get_metrics(run_id)
        stability = self.get_stability(run_id)

        # Compute summary statistics
        val_accs = [e["validation_accuracy"] for e in metrics if e["validation_accuracy"] is not None]
        test_accs = [e["test_accuracy"] for e in metrics if e["test_accuracy"] is not None]

        return {
            "run_id": run_id,
            "total_events": len(events),
            "start_time": events[0]["timestamp"],
            "end_time": events[-1]["timestamp"],
            "duration": events[-1]["timestamp"] - events[0]["timestamp"],
            "modifications_approved": sum(1 for e in events if e["event_type"] == "MODIFICATION_APPROVED"),
            "modifications_rejected": sum(1 for e in events if e["event_type"] == "MODIFICATION_REJECTED"),
            "rollbacks": sum(1 for e in events if e["event_type"] == "ROLLBACK"),
            "instability_warnings": sum(1 for e in events if e["event_type"] == "INSTABILITY_WARNING"),
            "best_val_accuracy": max(val_accs) if val_accs else None,
            "best_test_accuracy": max(test_accs) if test_accs else None,
            "final_val_accuracy": val_accs[-1] if val_accs else None,
            "final_test_accuracy": test_accs[-1] if test_accs else None,
        }

    def get_checkpoints(self, run_id: str) -> List[Dict[str, Any]]:
        """Get checkpoint events for a run."""
        return self.get_events(
            run_id=run_id,
            event_type=EventType.CHECKPOINT_CREATED,
        )

    def clear_run(self, run_id: str) -> int:
        """Delete all events for a run. Returns number of deleted events."""
        with self._lock:
            conn = self._get_connection()
            try:
                cursor = conn.execute(
                    "DELETE FROM events WHERE run_id = ?", (run_id,)
                )
                conn.commit()
                return cursor.rowcount
            finally:
                conn.close()
