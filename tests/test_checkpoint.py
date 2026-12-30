"""A tiny linear layer on the CPU with a made-up gradient: nothing is trained."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from segment.checkpoint import load_checkpoint, save_checkpoint

Parts = tuple[torch.nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]


def parts() -> Parts:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=10)
    return model, optimizer, schedule


def draw() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_round_trip(tmp_path: Path) -> None:
    model, optimizer, schedule = parts()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    schedule.step()
    path = tmp_path / "run.ckpt"
    save_checkpoint(path, {"name": "a"}, model, optimizer, schedule, 3, 0.25, [{"epoch": 3}])
    expected_draw = draw()

    other_model, other_optimizer, other_schedule = parts()
    draw()
    restored = load_checkpoint(path, {"name": "a"}, other_model, other_optimizer, other_schedule)

    assert restored == (3, 0.25, [{"epoch": 3}])
    assert draw() == expected_draw
    assert other_schedule.get_last_lr() == schedule.get_last_lr()
    for name, value in model.state_dict().items():
        assert torch.equal(other_model.state_dict()[name], value)
    saved, loaded = optimizer.state_dict()["state"], other_optimizer.state_dict()["state"]
    for index, entry in saved.items():
        assert torch.equal(loaded[index]["exp_avg"], entry["exp_avg"])
    assert not path.with_suffix(".tmp").exists()


def test_refuses_different_settings(tmp_path: Path) -> None:
    model, optimizer, schedule = parts()
    path = tmp_path / "run.ckpt"
    save_checkpoint(path, {"batch_size": 4}, model, optimizer, schedule, 1, 0.0, [])
    with pytest.raises(ValueError):
        load_checkpoint(path, {"batch_size": 2}, model, optimizer, schedule)
