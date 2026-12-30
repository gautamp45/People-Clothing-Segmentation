"""Run a model over a dataset and pool one confusion matrix."""

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

from segment.metrics import confusion_matrix
from segment.model import NUM_CLASSES

# Logits upsampled to the mask size are large. The batch size used for scoring
# does not change the scores, because batch norm is fixed in eval mode.
EVAL_BATCH_SIZE = 1


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, dataset: torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor]]
) -> NDArray[np.int64]:
    """Predict at input size, upsample to the mask's size, then count pixels."""
    model.eval()
    target_device = next(model.parameters()).device
    total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    loader = torch.utils.data.DataLoader(dataset, batch_size=EVAL_BATCH_SIZE)
    for images, masks in loader:
        logits = model(images.to(target_device))
        logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        total += confusion_matrix(masks.numpy(), logits.argmax(1).cpu().numpy(), NUM_CLASSES)
    return total
