"""Score saved weights on one split and write results/<split>_<name>.json."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from segment.data import ClothingDataset, class_names, mask_path, read_split
from segment.evaluation import device, evaluate
from segment.metrics import background_only_matrix, iou_per_class, mean_iou, pixel_accuracy
from segment.model import WEIGHTS_DIR, UNet


def summarise(matrix: np.ndarray) -> dict[str, float]:
    return {
        "miou_with_background": mean_iou(matrix, include_background=True),
        "miou_without_background": mean_iou(matrix, include_background=False),
        "pixel_accuracy": pixel_accuracy(matrix),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    model = UNet(pretrained=False)
    state = torch.load(WEIGHTS_DIR / f"{args.name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    dataset = ClothingDataset(read_split(args.split), augment=False)
    matrix = evaluate(model.to(device()), dataset)

    names = class_names()
    iou = iou_per_class(matrix)
    images_with_class = np.zeros(len(names), dtype=int)
    for name in dataset.names:
        mask = np.array(Image.open(mask_path(name)))
        images_with_class[np.unique(mask)] += 1
    result = {
        "split": args.split,
        "images": len(dataset),
        "classes_scored": int((~np.isnan(iou)).sum()),
        "classes_absent": [name for name, value in zip(names, iou) if np.isnan(value)],
        "model": summarise(matrix),
        "background_only": summarise(background_only_matrix(matrix)),
        "per_class": [
            {
                "class": name,
                "iou": None if np.isnan(value) else float(value),
                "true_pixels": int(pixels),
                "images": int(count),
            }
            for name, value, pixels, count in zip(names, iou, matrix.sum(axis=1), images_with_class)
        ],
    }
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.split}_{args.name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "per_class"}, indent=2))
    for row in result["per_class"]:
        value = "n/a" if row["iou"] is None else f"{row['iou']:.4f}"
        print(f"{row['class']:<14}{value:>8}  images={row['images']}")


if __name__ == "__main__":
    main()
