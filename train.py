"""Train on splits/train.txt and keep the epoch with the best validation score.

The score is mean IoU without background. The test set is never read here.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel
from torch.nn import functional as F

from segment.checkpoint import load_checkpoint, save_checkpoint
from segment.data import ClothingDataset, read_split
from segment.evaluation import device, evaluate
from segment.metrics import mean_iou, pixel_accuracy
from segment.model import NUM_CLASSES, WEIGHTS_DIR, UNet


class Config(BaseModel):
    name: str
    epochs: int = 30
    batch_size: int = 8
    learning_rate: float = 3e-4
    dice_weight: float = 0.0
    seed: int = 0


def dice_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Soft Dice averaged over the classes present in the batch."""
    probabilities = logits.softmax(1)
    one_hot = F.one_hot(masks, NUM_CLASSES).permute(0, 3, 1, 2).float()
    intersection = (probabilities * one_hot).sum((0, 2, 3))
    total = probabilities.sum((0, 2, 3)) + one_hot.sum((0, 2, 3))
    present = one_hot.sum((0, 2, 3)) > 0
    return 1 - (2 * intersection[present] / total[present]).mean()


def train(config: Config, smoke: bool, resume: bool) -> None:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    train_names, val_names = read_split("train"), read_split("val")
    if smoke:
        train_names, val_names, config.epochs, config.batch_size = train_names[:4], val_names[:2], 1, 2
    train_set = ClothingDataset(train_names, augment=True)
    val_set = ClothingDataset(val_names, augment=False)
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=config.batch_size, shuffle=True, drop_last=True
    )

    model = UNet().to(device())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, total_steps=config.epochs * len(loader)
    )

    WEIGHTS_DIR.mkdir(exist_ok=True)
    history: list[dict[str, float]] = []
    best = -1.0
    done = 0
    checkpoint = WEIGHTS_DIR / f"{config.name}.ckpt"
    if resume:
        done, best, history = load_checkpoint(
            checkpoint, config.model_dump(), model, optimizer, schedule
        )
        print(f"resuming after epoch {done}", flush=True)

    for epoch in range(done + 1, config.epochs + 1):
        started = time.time()
        model.train()
        losses = []
        for images, masks in loader:
            images, masks = images.to(device()), masks.to(device())
            logits = model(images)
            loss = F.cross_entropy(logits, masks)
            if config.dice_weight:
                loss = loss + config.dice_weight * dice_loss(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())

        empty_cache()
        matrix = evaluate(model, val_set)
        empty_cache()
        record = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "val_miou_no_background": mean_iou(matrix, include_background=False),
            "val_miou": mean_iou(matrix, include_background=True),
            "val_pixel_accuracy": pixel_accuracy(matrix),
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if smoke:
            continue
        if record["val_miou_no_background"] > best:
            best = record["val_miou_no_background"]
            torch.save(model.state_dict(), WEIGHTS_DIR / f"{config.name}.pt")
        Path("results").mkdir(exist_ok=True)
        Path(f"results/train_{config.name}.json").write_text(
            json.dumps({"config": config.model_dump(), "history": history}, indent=2) + "\n"
        )
        save_checkpoint(
            checkpoint, config.model_dump(), model, optimizer, schedule, epoch, best, history
        )


def empty_cache() -> None:
    """Hand cached GPU memory back to the system; the Mac has only 8 GB."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--dice-weight", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true", help="two steps, saves nothing")
    parser.add_argument("--resume", action="store_true", help="continue from weights/<name>.ckpt")
    args = vars(parser.parse_args())
    smoke, resume = args.pop("smoke"), args.pop("resume")
    train(Config(**args), smoke, resume)


if __name__ == "__main__":
    main()
