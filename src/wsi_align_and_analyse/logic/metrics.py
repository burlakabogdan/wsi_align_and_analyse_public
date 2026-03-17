"""Metric utilities for evaluating alignment quality.

This module belongs to the logic layer (business logic).  GUI code must
never import anything from here that is UI-specific.

Provided metrics
----------------
1. Target Registration Error (TRE)
2. Intersection over Union (IoU)
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

__all__ = [
    "compute_tre",
    "compute_iou",
]


# -----------------------------------------------------------------------------
# Public helpers
# -----------------------------------------------------------------------------

def compute_tre(points_ref: Iterable[Tuple[float, float]],
                points_mov: Iterable[Tuple[float, float]]) -> float:
    """Compute mean Target Registration Error (TRE).

    Parameters
    ----------
    points_ref : iterable[(x, y)]
        Ground-truth / reference landmark coordinates.
    points_mov : iterable[(x, y)]
        Corresponding landmark coordinates after alignment.

    Returns
    -------
    float
        Average Euclidean distance between corresponding points.  If no
        points are provided, returns *nan*.
    """
    ref = np.asarray(list(points_ref), dtype=np.float64)
    mov = np.asarray(list(points_mov), dtype=np.float64)

    if ref.shape != mov.shape:
        raise ValueError(
            "points_ref and points_mov must have the same shape; "
            f"got {ref.shape} vs {mov.shape}"
        )
    if ref.size == 0:
        return float("nan")

    diffs = ref - mov
    dists = np.linalg.norm(diffs, axis=1)
    return float(np.mean(dists))


def compute_iou(mask_ref: np.ndarray, mask_mov: np.ndarray) -> float:
    """Compute Intersection over Union (IoU) for binary masks.

    Both inputs must be boolean/0-1 arrays of identical shape.  IoU is
    defined as |A ∩ B| / |A ∪ B|.  If the union is empty, returns 1.0
    (masks coincide and are empty).
    """
    if mask_ref.shape != mask_mov.shape:
        raise ValueError("mask_ref and mask_mov must have the same shape")

    # Convert to boolean arrays for logical ops
    a = mask_ref.astype(bool)
    b = mask_mov.astype(bool)

    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()

    if union == 0:
        return 1.0  # both masks empty ⇒ perfect overlap

    return float(intersection / union)
