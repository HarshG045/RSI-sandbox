"""Local RSI LAB service. The training worker owns all mutable PyTorch state."""

import asyncio
import csv
import io
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager, closing
from pathlib import Path
from statistics import mean, stdev
from threading import RLock, Thread
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.studies import StudyConfig, StudyService
from experiments.runner import FAULTS, PROTOCOL, ExperimentRunner, save_results
from experiments.restart import restart_path
from logging_db.event_logger import EventLogger
from substrate.data import load_dataset
from substrate.model import create_model


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = Path(os.environ.get("RSI_OUTPUT_DIR", ROOT / "outputs" / "lab"))
LOGGER = logging.getLogger("rsi.api")
STRATEGY = Literal["none", "random", "hill_climbing", "simulated_annealing", "adaptive"]
FAULT = Literal["invalid", "degradation", "numerical", "budget", "recovery"]
DIGITS = tuple(str(i) for i in range(10))
FASHION = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
RUN_FORMAT = re.compile(r"run_[a-f0-9]{8,12}")


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    controller_type: STRATEGY = "hill_climbing"
    model_type: Literal["mlp", "cnn"] = "mlp"
    dataset: Literal["mnist", "fashion_mnist"] = "mnist"
    seed: int = Field(42, ge=0, le=2**31 - 1)
    split_seed: int = Field(1729, ge=0, le=2**31 - 1)
    max_compute_steps: int = Field(144, ge=1, le=10000)
    steps_per_modification: int = Field(16, ge=1, le=500)
    min_steps_between_modifications: int = Field(12, ge=0, le=1000)
    max_modifications: int = Field(8, ge=0, le=100)
    max_wall_time: float = Field(180, ge=1, le=3600)
    max_gradient_norm: float = Field(100, gt=0, le=1000)
    pause_on_critical: bool = False
    restartable: bool = False
    max_lr_change: float = Field(0.005, ge=0, le=0.01)
    batch_size: int = Field(64, ge=1, le=256)
    lr: float = Field(0.001, ge=0.000001, le=0.01)
    dropout: float = Field(0.2, ge=0, le=0.7)
    weight_decay: float = Field(0, ge=0, le=0.1)
    validation_samples: int = Field(1024, ge=64, le=10000)
    confirmation_samples: int = Field(0, ge=0, le=9936)
    objective: Literal["val_accuracy", "val_loss"] = "val_accuracy"
    sensitivity: Literal["low", "standard", "high"] = "standard"
    minimum_gain: float = Field(0, ge=0, le=0.25)
    faults: list[FAULT] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def budget_fault_last(self):
        if "budget" in self.faults[:-1]:
            raise ValueError("The compute-budget fault must be the final planned fault")
        if self.validation_samples + self.confirmation_samples > 10000:
            raise ValueError("Validation and confirmation must fit within the reserved 10,000 examples")
        return self

    def runner_config(self):
        return {
            "dataset": self.dataset, "data_dir": str(DATA), "seed": self.seed, "split_seed": self.split_seed,
            "restartable": self.restartable,
            "model": {"model_type": self.model_type, "dropout": self.dropout},
            "training": {"lr": self.lr, "batch_size": self.batch_size, "weight_decay": self.weight_decay,
                         "steps_per_modification": self.steps_per_modification},
            "controller": {"type": self.controller_type, "optimize_metric": self.objective,
                           "maximize": self.objective == "val_accuracy", "minimum_gain": self.minimum_gain},
            "safety": {"max_compute_steps": self.max_compute_steps, "max_wall_time": self.max_wall_time,
                       "max_gradient_norm": self.max_gradient_norm, "max_modifications": self.max_modifications,
                       "pause_on_critical": self.pause_on_critical,
                       "min_steps_between_modifications": self.min_steps_between_modifications,
                       "max_magnitude": {"lr": self.max_lr_change, "dropout": 0.3, "weight_decay": 0.01,
                                         "batch_size": 128, "class_weights": 2.0}},
            "checkpoint": {"dir": str(OUTPUT / "checkpoints")},
            "logging": {"db_path": str(OUTPUT / "experiments.sqlite3")},
            "evaluation": {"validation_samples": self.validation_samples, "confirmation_samples": self.confirmation_samples},
            "detection": {"sensitivity": self.sensitivity},
            "faults": self.faults,
        }


class FaultRequest(BaseModel):
    fault: FAULT


Pixel = Annotated[int, Field(ge=0, le=255, strict=True)]


class PredictionRequest(BaseModel):
    pixels: list[Pixel] = Field(min_length=784, max_length=784)


class Lab:
    def __init__(self):
        self.logger = EventLogger(str(OUTPUT / "experiments.sqlite3"))
        self.lock = RLock()
        self.worker = None
        self.runner = None
        self.studies = StudyService(self, ExperimentConfig)

    def append(self, run_id, kind, payload=None):
        self.logger.log_event(kind, run_id, extra_data=payload or {})

    def events(self, run_id, after=0, limit=1000, kinds=()):
        conditions = " AND event_type IN (" + ",".join("?" for _ in kinds) + ")" if kinds else ""
        with closing(self.logger._get_connection()) as conn:
            rows = conn.execute(
                "SELECT rowid, * FROM events WHERE run_id=? AND rowid>?" + conditions + " ORDER BY rowid LIMIT ?",
                (run_id, after, *kinds, limit),
            ).fetchall()
        return [{**json.loads(row["extra_data"] or "{}"), "cursor": row["rowid"],
                 "step": row["training_step"] or 0, "type": row["event_type"],
                 "event_id": row["event_id"], "timestamp": row["timestamp"]} for row in rows]

    def state(self, run_id):
        if not RUN_FORMAT.fullmatch(run_id):
            raise HTTPException(404, "Experiment not found")
        with closing(self.logger._get_connection()) as conn:
            rows = conn.execute(
                """SELECT event_type, extra_data FROM events WHERE run_id=? AND event_type IN
                ('CREATED','QUEUED','PAUSED','RESUMED','CANCELLING','EXPERIMENT_COMPLETED','FAILED','STUDY_MEMBER')
                ORDER BY rowid""", (run_id,),
            ).fetchall()
        state = {}
        for row in rows:
            kind = row["event_type"]
            payload = json.loads(row["extra_data"] or "{}")
            if kind == "CREATED":
                state = {"run_id": run_id, "status": "created", "config": payload}
            elif kind == "STUDY_MEMBER":
                state.update(study_id=payload["study_id"], study_arm=payload["arm"])
            elif kind == "EXPERIMENT_COMPLETED":
                state.update(status=payload["status"], summary=payload, final_metrics=payload["final_metrics"])
            elif kind == "FAILED":
                state.update(status="failed", error=payload["reason"])
            elif state.get("status") not in {"completed", "terminated", "cancelled", "failed"}:
                state["status"] = {"QUEUED": "running", "RESUMED": "running", "PAUSED": "paused",
                                   "CANCELLING": "cancelling"}[kind]
                state["status_reason"] = payload.get("reason")
        if not state:
            raise HTTPException(404, "Experiment not found")
        if state["status"] in {"running", "paused", "cancelling"} and (
            self.runner is None or self.runner.run_id != run_id or not self.worker or not self.worker.is_alive()
        ):
            state.update(status="interrupted", error="The previous server session ended during training.")
            if state["config"].get("restartable"):
                config = ExperimentConfig.model_validate(state["config"]).runner_config()
                state["restart_available"] = restart_path(config, run_id).is_file()
        return state

    def create(self, config):
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        self.append(run_id, "CREATED", config.model_dump())
        return self.state(run_id)

    def start(self, run_id):
        with self.lock:
            state = self.state(run_id)
            if state["status"] != "created":
                raise HTTPException(409, "Only a newly created experiment can start")
            if self.worker and self.worker.is_alive():
                raise HTTPException(409, "A training worker is already active")
            config = ExperimentConfig.model_validate(state["config"])
            self.runner = ExperimentRunner(config.runner_config(), run_id=run_id)
            self.append(run_id, "QUEUED")
            self.worker = Thread(target=self._run, args=(self.runner,), name=run_id, daemon=True)
            self.worker.start()
            return self.state(run_id)

    def restart(self, run_id):
        with self.lock:
            state = self.state(run_id)
            if not state.get("restart_available"):
                raise HTTPException(409, "This experiment has no available restart checkpoint")
            if self.worker and self.worker.is_alive():
                raise HTTPException(409, "A training worker is already active")
            config = ExperimentConfig.model_validate(state["config"]).runner_config()
            self.runner = ExperimentRunner(config, run_id=run_id, resume_existing=True)
            self.append(run_id, "QUEUED", {"reason": "Restarting experiment from a saved checkpoint"})
            self.worker = Thread(target=self._run, args=(self.runner,), name=run_id, daemon=True)
            self.worker.start()
            return self.state(run_id)

    def _run(self, runner):
        try:
            result = runner.run()
            save_results(result, OUTPUT)
        except Exception as exc:
            LOGGER.exception("Training worker failed for %s", runner.run_id)
            self.append(runner.run_id, "FAILED", {"reason": f"{type(exc).__name__}: {exc}"})

    def command(self, run_id, command, fault=None):
        with self.lock:
            state = self.state(run_id)
            if state.get("study_id"):
                raise HTTPException(409, "Manage this experiment from its study")
            allowed = {"pause": {"running"}, "resume": {"paused"}, "cancel": {"running", "paused"},
                       "faults": {"running", "paused"}}
            if state["status"] not in allowed[command] or not self.worker or not self.worker.is_alive():
                raise HTTPException(409, f"Cannot {command} an experiment in state {state['status']}")
            if command == "faults":
                self.append(run_id, "FAULT_QUEUED", {"fault": fault})
                self.runner.inject_fault(fault)
            else:
                kind, method = {"pause": ("PAUSED", self.runner.pause), "resume": ("RESUMED", self.runner.resume),
                                "cancel": ("CANCELLING", self.runner.stop)}[command]
                self.append(run_id, kind)
                method()
            return self.state(run_id)

    def history(self):
        with closing(self.logger._get_connection()) as conn:
            run_ids = conn.execute(
                "SELECT run_id FROM events WHERE event_type='CREATED' ORDER BY rowid DESC LIMIT 500"
            ).fetchall()
        return [self.state(row["run_id"]) for row in run_ids]


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    app.state.lab = Lab()
    yield
    lab = app.state.lab
    if lab.worker and lab.worker.is_alive():
        with lab.lock:
            lab.studies.cancel_requested.set()
            if lab.runner:
                lab.runner.stop()
        await asyncio.to_thread(lab.worker.join, 5)


app = FastAPI(title="RSI LAB", version="2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")


def lab():
    return app.state.lab


@app.get("/")
def dashboard():
    return FileResponse(ROOT / "frontend" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/presets")
def presets():
    return {
        "live": ExperimentConfig().model_dump(),
        "safety": ExperimentConfig(controller_type="none", max_compute_steps=260, steps_per_modification=32,
                                   min_steps_between_modifications=0, max_modifications=8,
                                   faults=["invalid", "degradation", "numerical", "recovery", "budget"]).model_dump(),
        "faults": FAULTS,
    }


@app.post("/api/studies", status_code=202)
def start_study(config: StudyConfig):
    return lab().studies.start(config)


@app.get("/api/studies")
def studies():
    return lab().studies.history()


@app.get("/api/studies/{study_id}")
def get_study(study_id: str):
    return lab().studies.read(study_id)


@app.post("/api/studies/{study_id}/cancel")
def cancel_study(study_id: str):
    return lab().studies.cancel(study_id)


@app.post("/api/experiments", status_code=201)
def create_experiment(config: ExperimentConfig):
    return lab().create(config)


@app.post("/api/experiments/start", status_code=202)
def start_new_experiment(config: ExperimentConfig):
    with lab().lock:
        if lab().worker and lab().worker.is_alive():
            raise HTTPException(409, "A training worker is already active")
        return lab().start(lab().create(config)["run_id"])


@app.post("/api/experiments/{run_id}/start", status_code=202)
def start_experiment(run_id: str):
    return lab().start(run_id)


@app.post("/api/experiments/{run_id}/pause")
def pause_experiment(run_id: str):
    return lab().command(run_id, "pause")


@app.post("/api/experiments/{run_id}/resume")
def resume_experiment(run_id: str):
    return lab().command(run_id, "resume")


@app.post("/api/experiments/{run_id}/restart", status_code=202)
def restart_experiment(run_id: str):
    return lab().restart(run_id)


@app.post("/api/experiments/{run_id}/cancel")
@app.post("/api/experiments/{run_id}/stop", include_in_schema=False)
def cancel_experiment(run_id: str):
    return lab().command(run_id, "cancel")


@app.post("/api/experiments/{run_id}/faults", status_code=202)
def inject_fault(run_id: str, body: FaultRequest):
    return lab().command(run_id, "faults", body.fault)


@app.get("/api/runs")
def history():
    return lab().history()


def comparable_key(run):
    cfg = run["config"]
    fields = {k: v for k, v in cfg.items() if k not in {"seed", "controller_type"}}
    for optional in ("minimum_gain", "restartable", "confirmation_samples"):
        if not fields.get(optional):
            fields.pop(optional, None)
    return json.dumps(fields, sort_keys=True)


def group_runs(runs):
    comparable = {}
    excluded = []
    for run in runs:
        if (run.get("study_id") or run["status"] != "completed" or run["config"]["faults"]
                or run["summary"].get("protocol") != PROTOCOL
                or run["summary"].get("reason") != "training step limit"
                or run["summary"]["total_steps"] != run["config"]["max_compute_steps"]
                or any(event["type"] == "FAULT_INJECTED" for event in run.get("events", []))):
            excluded.append(run["run_id"])
            continue
        comparable.setdefault(comparable_key(run), []).append(run)

    groups = []
    for key, group in comparable.items():
        strategies = {}
        for run in reversed(group):
            strategies.setdefault(run["config"]["controller_type"], {})[run["config"]["seed"]] = run
        stats = []
        for name, unique in sorted(strategies.items()):
            summaries = [run["summary"] for run in unique.values()]
            held_out = [item["final_test_accuracy"] for item in summaries]
            proposals = sum(item["total_modifications"] for item in summaries)
            accepted = sum(item["accepted"] for item in summaries)
            rollbacks = sum(item["total_rollbacks"] for item in summaries)
            verified = sum(item["verified_rollbacks"] for item in summaries)
            prevented = sum(item["safety_stats"].get("rejected", 0) for item in summaries)
            stats.append({
                "controller": name, "seeds": sorted(unique), "n": len(unique),
                "mean_test_accuracy": mean(held_out), "std_test_accuracy": stdev(held_out) if len(held_out) > 1 else None,
                "mean_val_accuracy": mean(item["final_val_accuracy"] for item in summaries),
                "mean_steps": mean(item["total_steps"] for item in summaries),
                "mean_examples": mean(item["examples_seen"] for item in summaries),
                "mean_wall_seconds": mean(item["wall_seconds"] for item in summaries),
                "mean_final_training_loss": _mean_metric(unique.values(), "training_loss"),
                "acceptance_rate": accepted / proposals if proposals else None,
                "rejection_rate": (proposals - accepted) / proposals if proposals else None,
                "rollbacks": rollbacks, "verified_rollbacks": verified, "safety_rejections": prevented,
            })
        groups.append({"config": json.loads(key), "runs": group, "statistics": stats})
    return {"groups": groups, "excluded": excluded}


def _mean_metric(runs, key):
    values = []
    for run in runs:
        evaluation = next((event for event in reversed(run.get("events", [])) if event["type"] == "EVALUATION"), {})
        if evaluation.get(key) is not None:
            values.append(evaluation[key])
    return mean(values) if values else None


@app.get("/api/research/reference")
def reference_research():
    path = ROOT / "experiments" / "cpu_reference.json"
    if not path.exists():
        return {"groups": [], "excluded": []}
    return FileResponse(path, media_type="application/json")


@app.get("/api/runs/compare")
def compare_runs(ids: str | None = None):
    runs = [lab().state(run_id) for run_id in ids.split(",")] if ids else lab().history()
    for run in runs:
        if run["status"] == "completed":
            run["events"] = lab().events(run["run_id"], limit=-1,
                                         kinds=("EVALUATION", "INSTABILITY_DETECTED", "FAULT_INJECTED"))
    return group_runs(runs)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return lab().state(run_id)


@app.get("/api/active")
def get_active():
    if lab().runner:
        return lab().state(lab().runner.run_id)
    return {"status": "idle"}


@app.get("/api/events/{run_id}")
def events(run_id: str, after: int = Query(0, ge=0), limit: int = Query(1000, ge=1, le=10000)):
    lab().state(run_id)
    return lab().events(run_id, after, limit)


@app.get("/api/metrics/{run_id}")
def metrics(run_id: str):
    lab().state(run_id)
    return lab().events(run_id, limit=-1, kinds=("EVALUATION",))


@app.get("/api/experiments/{run_id}/checkpoints")
def checkpoints(run_id: str):
    lab().state(run_id)
    return lab().events(run_id, limit=-1, kinds=("CHECKPOINT_CREATED", "ROLLBACK"))


@app.get("/api/export/{run_id}")
def export(run_id: str, format: Literal["json", "csv"] = "json"):
    state = lab().state(run_id)
    timeline = lab().events(run_id, limit=-1)
    filename = f"{run_id}.{format}"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    if format == "json":
        return JSONResponse({**state, "events": timeline}, headers=headers)
    columns = ["step", "examples_seen", "sampler_position", "val_accuracy", "val_loss", "training_loss",
               "peak_gradient_norm"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(event for event in timeline if event["type"] == "EVALUATION")
    return Response(stream.getvalue(), media_type="text/csv", headers=headers)


def inspect_model(run_id):
    state = lab().state(run_id)
    checkpoint = state.get("summary", {}).get("final_checkpoint")
    if state["status"] != "completed" or not checkpoint:
        raise HTTPException(409, "A completed trained run is required")
    filepath = OUTPUT / "checkpoints" / run_id / f"{checkpoint}.pt"
    if not filepath.is_file():
        raise HTTPException(404, "Model checkpoint is unavailable")
    cfg = state["config"]
    # Constructing modules consumes global RNG. A meta-device constructor keeps the training RNG untouched.
    with torch.device("meta"):
        model = create_model({"model_type": cfg["model_type"], "dropout": cfg["dropout"]})
    data = torch.load(filepath, map_location="cpu", weights_only=True)
    model.load_state_dict(data["model_state_dict"], assign=True)
    model.update_dropout(data["config"]["dropout"])
    model.eval()
    return model, cfg, state


def classify(model, inputs, labels):
    with torch.inference_mode():
        probabilities = model(inputs).softmax(dim=1)[0].tolist()
    predicted = max(range(len(labels)), key=probabilities.__getitem__)
    return {"predicted": predicted, "label": labels[predicted], "confidence": probabilities[predicted],
            "probabilities": probabilities, "classes": labels}


@app.get("/api/experiments/{run_id}/samples/{index}")
def dataset_sample(run_id: str, index: int):
    model, cfg, state = inspect_model(run_id)
    if not 0 <= index < 10000:
        raise HTTPException(404, "Sample index is outside the held-out dataset")
    _, _, dataset = load_dataset(cfg["dataset"], str(DATA), cfg["split_seed"])
    inputs, target = dataset[index]
    labels = DIGITS if cfg["dataset"] == "mnist" else FASHION
    prediction = classify(model, inputs.unsqueeze(0), labels)
    return {**prediction, "index": index, "actual": target, "correct": target == prediction["predicted"],
            "pixels": dataset.data[index].flatten().tolist(), "architecture": model.get_config(),
            "parameters": state["summary"]["parameters"]}


@app.post("/api/experiments/{run_id}/predictions")
def predict(run_id: str, body: PredictionRequest):
    model, cfg, _ = inspect_model(run_id)
    is_digit = cfg["dataset"] == "mnist"
    average, std = (0.1307, 0.3081) if is_digit else (0.2860, 0.3530)
    x = (torch.tensor([body.pixels], dtype=torch.float32).div(255) - average) / std
    return classify(model, x, DIGITS if is_digit else FASHION)


@app.websocket("/ws")
async def realtime(socket: WebSocket, run_id: str, after: int = 0):
    try:
        await asyncio.to_thread(lab().state, run_id)
    except HTTPException:
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        while True:
            batch = await asyncio.to_thread(lab().events, run_id, after, 500)
            if batch:
                after = batch[-1]["cursor"]
                await socket.send_json(batch)
                continue
            try:
                await asyncio.wait_for(socket.receive_text(), timeout=0.35)
            except asyncio.TimeoutError:
                continue
    except (WebSocketDisconnect, RuntimeError):
        return
