from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["subpixel_peak_offset"]


def subpixel_peak_offset(result: np.ndarray, max_loc: tuple[int, int]) -> Tuple[float, float]:
    """Estimate a sub-pixel NCC peak offset from a 3x3 neighborhood.

    Returns ``(dx, dy)`` relative to ``max_loc``. If the peak touches the map
    border or the local quadratic fit is ill-conditioned, ``(0.0, 0.0)`` is
    returned.
    """
    mx, my = int(max_loc[0]), int(max_loc[1])
    h, w = result.shape[:2]
    if mx <= 0 or my <= 0 or mx >= w - 1 or my >= h - 1:
        return 0.0, 0.0

    patch = np.asarray(result[my - 1:my + 2, mx - 1:mx + 2], dtype=np.float64)
    if patch.shape != (3, 3) or not np.all(np.isfinite(patch)):
        return 0.0, 0.0

    denom_x = 2.0 * patch[1, 1] - patch[1, 0] - patch[1, 2]
    denom_y = 2.0 * patch[1, 1] - patch[0, 1] - patch[2, 1]

    dx = 0.0
    dy = 0.0
    if abs(denom_x) > 1e-12:
        dx = 0.5 * (patch[1, 2] - patch[1, 0]) / denom_x
    if abs(denom_y) > 1e-12:
        dy = 0.5 * (patch[2, 1] - patch[0, 1]) / denom_y

    dx = float(max(-1.0, min(1.0, dx)))
    dy = float(max(-1.0, min(1.0, dy)))
    return dx, dy
