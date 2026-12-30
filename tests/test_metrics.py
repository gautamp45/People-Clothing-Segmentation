"""Every expected value here is worked out by hand in the comments."""

import numpy as np
import pytest

from segment.metrics import (
    background_only_matrix,
    confusion_matrix,
    iou_per_class,
    mean_iou,
    pixel_accuracy,
)

TARGET = np.array([[0, 0, 0, 0], [1, 1, 2, 2]])
PRED = np.array([[0, 0, 0, 1], [1, 0, 2, 3]])


def test_confusion_matrix() -> None:
    expected = [[3, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]]
    assert confusion_matrix(TARGET, PRED, 4).tolist() == expected


def test_iou_per_class() -> None:
    iou = iou_per_class(confusion_matrix(TARGET, PRED, 4))
    # class 0: 3 / (4 true + 4 predicted - 3) = 3/5
    # class 1: 1 / (2 + 2 - 1) = 1/3
    # class 2: 1 / (2 + 1 - 1) = 1/2
    # class 3: no true pixels, so not scored
    assert iou[:3] == pytest.approx([3 / 5, 1 / 3, 1 / 2])
    assert np.isnan(iou[3])


def test_mean_with_and_without_background() -> None:
    matrix = confusion_matrix(TARGET, PRED, 4)
    assert mean_iou(matrix, include_background=True) == pytest.approx((3 / 5 + 1 / 3 + 1 / 2) / 3)
    assert mean_iou(matrix, include_background=False) == pytest.approx((1 / 3 + 1 / 2) / 2)
    assert pixel_accuracy(matrix) == pytest.approx(5 / 8)


def test_background_only_model() -> None:
    matrix = background_only_matrix(confusion_matrix(TARGET, PRED, 4))
    # background: 4 true of 8 pixels, all predicted background = 4/8
    assert mean_iou(matrix, include_background=True) == pytest.approx((1 / 2) / 3)
    assert mean_iou(matrix, include_background=False) == 0.0


def test_pooled_over_images_not_averaged_per_image() -> None:
    first = confusion_matrix(np.array([1]), np.array([1]), 2)
    second = confusion_matrix(np.array([1, 1, 1]), np.array([0, 0, 0]), 2)
    # pooled: 1 hit of 4 true pixels; a per-image average would give 0.5
    assert iou_per_class(first + second)[1] == pytest.approx(1 / 4)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        confusion_matrix(np.zeros((2, 2), int), np.zeros((2, 3), int), 2)
