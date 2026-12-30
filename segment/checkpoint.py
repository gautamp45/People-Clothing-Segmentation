"""Save and restore everything a training run needs to continue after a stop."""

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def save_checkpoint(
    path: Path,
    config: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best: float,
    history: list[dict[str, float]],
) -> None:
    """Write to a temporary file first, so a stop mid-write keeps the old one."""
    name, keys, position, has_gauss, cached = np.random.get_state()
    state = {
        "config": config,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "schedule": schedule.state_dict(),
        "epoch": epoch,
        "best": best,
        "history": history,
        "python_rng": random.getstate(),
        "numpy_rng": (name, keys.tolist(), position, has_gauss, cached),
        "torch_rng": torch.get_rng_state(),
    }
    partial = path.with_suffix(".tmp")
    torch.save(state, partial)
    os.replace(partial, path)


def load_checkpoint(
    path: Path,
    config: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[int, float, list[dict[str, float]]]:
    """Restore the states in place and return (last epoch, best score, history)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config:
        raise ValueError(f"checkpoint was made with {state['config']}, not {config}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    random.setstate(state["python_rng"])
    name, keys, position, has_gauss, cached = state["numpy_rng"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch_rng"])
    return state["epoch"], state["best"], state["history"]
