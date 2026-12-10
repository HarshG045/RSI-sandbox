"""
Checkpoint Manager — save and restore full experiment state.

Before every accepted modification:
  1. Save model state_dict
  2. Save optimizer state_dict
  3. Save training configuration
  4. Save random seed/RNG state
  5. Assign a sequential checkpoint ID
  6. Record in the checkpoint index

On rollback, restores ALL of: model, optimizer, config, and step count.
Does NOT simply reload model weights while leaving incompatible
optimizer/configuration state.
"""

import os
import time
from pathlib import Path
from copy import deepcopy
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim


@dataclass
class CheckpointInfo:
    """Metadata for a saved checkpoint."""
    checkpoint_id: str
    run_id: str
    step: int
    timestamp: float
    filepath: str
    config: Dict[str, Any]


class CheckpointManager:
    """
    Manages saving and restoring experiment checkpoints.

    Checkpoints include full state: model, optimizer, config,
    RNG state, and step count. This ensures rollback produces
    an identical state, not just matching model weights.
    """

    def __init__(
        self,
        checkpoint_dir: str = "outputs/checkpoints",
    ):
        """
        Args:
            checkpoint_dir: Base directory for checkpoint files.
        """
        self.checkpoint_dir = checkpoint_dir
        self._checkpoints: Dict[str, CheckpointInfo] = {}
        self._counter = 0

    def save(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        config: Dict[str, Any],
        step: int,
        run_id: str,
        sampler_position: int = 0,
    ) -> str:
        """
        Save a complete checkpoint.

        Args:
            model: The model to checkpoint.
            optimizer: The optimizer to checkpoint.
            config: Current training configuration.
            step: Current training step.
            run_id: Experiment run identifier.

        Returns:
            checkpoint_id: The ID assigned to this checkpoint.
        """
        self._counter += 1
        checkpoint_id = f"checkpoint_{self._counter:04d}"

        # Create run-specific directory
        run_dir = os.path.join(self.checkpoint_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        filepath = os.path.join(run_dir, f"{checkpoint_id}.pt")

        # Save everything needed for perfect restoration
        checkpoint_data = {
            "checkpoint_id": checkpoint_id,
            "run_id": run_id,
            "step": step,
            "timestamp": time.time(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": deepcopy(config),
            "sampler_position": sampler_position,
            "torch_rng_state": torch.get_rng_state(),
        }

        # Include CUDA RNG state if available
        if torch.cuda.is_available() and torch.cuda.current_device() >= 0:
            try:
                checkpoint_data["cuda_rng_state"] = torch.cuda.get_rng_state()
            except RuntimeError:
                pass

        torch.save(checkpoint_data, filepath + ".tmp")
        os.replace(filepath + ".tmp", filepath)

        # Record in index
        info = CheckpointInfo(
            checkpoint_id=checkpoint_id,
            run_id=run_id,
            step=step,
            timestamp=checkpoint_data["timestamp"],
            filepath=filepath,
            config=deepcopy(config),
        )
        self._checkpoints[checkpoint_id] = info

        return checkpoint_id

    def restore(
        self,
        checkpoint_id: str,
        model: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
    ) -> Tuple[Dict[str, Any], int]:
        """
        Restore full state from a checkpoint.

        This restores model parameters, optimizer state, configuration,
        and RNG state. It does NOT simply reload model weights.

        Args:
            checkpoint_id: ID of the checkpoint to restore.
            model: Model to load state into.
            optimizer: Optimizer to load state into.
            device: Device to map tensors to.

        Returns:
            Tuple of (config_dict, step_number).

        Raises:
            ValueError: If checkpoint_id is not found.
        """
        info = self._checkpoints.get(checkpoint_id)
        if info is None:
            raise ValueError(f"Checkpoint not found: {checkpoint_id}")

        if not os.path.exists(info.filepath):
            raise FileNotFoundError(
                f"Checkpoint file missing: {info.filepath}"
            )

        checkpoint_data = self.read(checkpoint_id)

        # Restore model state
        model.load_state_dict(checkpoint_data["model_state_dict"])

        # Restore optimizer state
        optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])

        # Restore RNG state for reproducibility
        if "torch_rng_state" in checkpoint_data:
            torch.set_rng_state(checkpoint_data["torch_rng_state"])

        if (
            "cuda_rng_state" in checkpoint_data
            and torch.cuda.is_available()
        ):
            try:
                torch.cuda.set_rng_state(checkpoint_data["cuda_rng_state"])
            except RuntimeError:
                pass

        config = checkpoint_data["config"]
        if "dropout" in config and hasattr(model, "update_dropout"):
            model.update_dropout(config["dropout"])
        step = checkpoint_data["step"]

        return config, step

    def read(self, checkpoint_id: str) -> Dict[str, Any]:
        info = self.get_info(checkpoint_id)
        if info is None:
            raise ValueError(f"Checkpoint not found: {checkpoint_id}")
        return torch.load(info.filepath, map_location="cpu", weights_only=True)

    def adopt(self, run_id: str, checkpoint_id: str) -> None:
        """Register a checkpoint belonging to an interrupted run."""
        directory = Path(self.checkpoint_dir) / run_id
        files = {path.stem: path for path in directory.glob("checkpoint_*.pt")
                 if path.stem.removeprefix("checkpoint_").isdigit()}
        if checkpoint_id not in files:
            raise FileNotFoundError(f"Restart checkpoint {checkpoint_id} is missing")
        path = files[checkpoint_id]
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["run_id"] != run_id or state["checkpoint_id"] != checkpoint_id:
            raise ValueError("Checkpoint identity differs from the restart record")
        self._counter = max(self._counter, *(int(key.removeprefix("checkpoint_")) for key in files))
        self._checkpoints[checkpoint_id] = CheckpointInfo(checkpoint_id, run_id, state["step"],
                                                          state["timestamp"], str(path), state["config"])

    def has_checkpoint(self, run_id: Optional[str] = None) -> bool:
        """Check if any checkpoint exists (optionally for a specific run)."""
        if run_id is None:
            return len(self._checkpoints) > 0
        return any(
            c.run_id == run_id for c in self._checkpoints.values()
        )

    def get_latest(self, run_id: str) -> Optional[str]:
        """Get the latest checkpoint ID for a run."""
        run_checkpoints = [
            c for c in self._checkpoints.values()
            if c.run_id == run_id
        ]
        if not run_checkpoints:
            return None
        latest = max(run_checkpoints, key=lambda c: c.step)
        return latest.checkpoint_id

    def list_checkpoints(self, run_id: str) -> List[CheckpointInfo]:
        """List all checkpoints for a run, ordered by step."""
        run_checkpoints = [
            c for c in self._checkpoints.values()
            if c.run_id == run_id
        ]
        return sorted(run_checkpoints, key=lambda c: c.step)

    def get_info(self, checkpoint_id: str) -> Optional[CheckpointInfo]:
        """Get metadata for a specific checkpoint."""
        return self._checkpoints.get(checkpoint_id)

    def reset(self) -> None:
        """Reset the checkpoint manager (does not delete files)."""
        self._checkpoints.clear()
        self._counter = 0
