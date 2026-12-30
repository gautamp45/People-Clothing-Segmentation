"""IoU computed from one confusion matrix pooled over a whole image set."""

import numpy as np
from numpy.typing import NDArray

BACKGROUND = 0


def confusion_matrix(
    target: NDArray[np.integer], pred: NDArray[np.integer], num_classes: int
) -> NDArray[np.int64]:
    """Pixel counts with true classes on the rows and predicted on the columns."""
    if target.shape != pred.shape:
        raise ValueError(f"shape mismatch: {target.shape} != {pred.shape}")
    index = target.astype(np.int64).ravel() * num_classes + pred.astype(np.int64).ravel()
    counts = np.bincount(index, minlength=num_classes**2)
    return counts.reshape(num_classes, num_classes)


def iou_per_class(matrix: NDArray[np.int64]) -> NDArray[np.float64]:
    """IoU for each class; NaN for a class with no true pixels in the set.

    A wrong prediction of such a class still counts against the class the pixel
    really belongs to, because it is missing from that class's intersection.
    """
    intersection = np.diag(matrix).astype(np.float64)
    true_pixels = matrix.sum(axis=1)
    union = true_pixels + matrix.sum(axis=0) - np.diag(matrix)
    result = np.full(len(matrix), np.nan)
    present = true_pixels > 0
    result[present] = intersection[present] / union[present]
    return result


def mean_iou(matrix: NDArray[np.int64], include_background: bool) -> float:
    """Unweighted mean IoU over the classes that have true pixels."""
    iou = iou_per_class(matrix)
    if not include_background:
        iou = np.delete(iou, BACKGROUND)
    return float(np.nanmean(iou))


def pixel_accuracy(matrix: NDArray[np.int64]) -> float:
    return float(np.diag(matrix).sum() / matrix.sum())


def background_only_matrix(matrix: NDArray[np.int64]) -> NDArray[np.int64]:
    """The matrix a model that predicts only background would get on the same set."""
    result = np.zeros_like(matrix)
    result[:, BACKGROUND] = matrix.sum(axis=1)
    return result
