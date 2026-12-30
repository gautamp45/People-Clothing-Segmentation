"""Loading the dataset from data/dataset, resizing and augmenting it."""

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as F

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "dataset"
IMAGE_DIR = DATASET_DIR / "png_images" / "IMAGES"
MASK_DIR = DATASET_DIR / "png_masks" / "MASKS"
SPLIT_DIR = ROOT / "splits"

# (height, width). The photos are portrait, 825 x 550.
INPUT_SIZE = (576, 384)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def class_names() -> list[str]:
    """Names indexed by mask value. Value 0 is called "null" in labels.csv."""
    with open(DATASET_DIR / "labels.csv", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    names = [name for _, name in sorted(rows, key=lambda row: int(row[0]))]
    names[0] = "background"
    return names


def read_split(split: str) -> list[str]:
    return (SPLIT_DIR / f"{split}.txt").read_text().split()


def mask_path(image_name: str) -> Path:
    return MASK_DIR / image_name.replace("img_", "seg_")


class ClothingDataset(torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Images at INPUT_SIZE, cached in memory.

    Training masks are resized with the images and augmented. Evaluation masks
    stay at their original size, so scores are measured on the real labels.
    """

    def __init__(self, names: list[str], augment: bool) -> None:
        self.augment = augment
        self.images: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []
        height, width = INPUT_SIZE
        for name in names:
            image = Image.open(IMAGE_DIR / name).convert("RGB")
            image = image.resize((width, height), Image.Resampling.BILINEAR)
            mask = Image.open(mask_path(name))
            if augment:
                mask = mask.resize((width, height), Image.Resampling.NEAREST)
            self.images.append(torch.from_numpy(np.array(image)).permute(2, 0, 1))
            self.masks.append(torch.from_numpy(np.array(mask)))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.images[index], self.masks[index].unsqueeze(0)
        if self.augment:
            image, mask = augment(image, mask)
        image = F.normalize(image.float() / 255.0, IMAGENET_MEAN, IMAGENET_STD)
        return image, mask.squeeze(0).long()


def augment(image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Random flip, rotation, scale, shift and colour change (training only)."""
    if random.random() < 0.5:
        image, mask = F.horizontal_flip(image), F.horizontal_flip(mask)
    angle = random.uniform(-10, 10)
    scale = random.uniform(0.75, 1.5)
    shift = [round(random.uniform(-0.1, 0.1) * side) for side in (INPUT_SIZE[1], INPUT_SIZE[0])]
    image = F.affine(image, angle, shift, scale, [0.0], InterpolationMode.BILINEAR)
    mask = F.affine(mask, angle, shift, scale, [0.0], InterpolationMode.NEAREST)
    image = F.adjust_brightness(image, random.uniform(0.8, 1.2))
    image = F.adjust_contrast(image, random.uniform(0.8, 1.2))
    return image, mask
