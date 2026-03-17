"""Rough alignment via log-polar phase correlation.

Returns rotation (deg), scale, and translation (dx, dy) that maps *mov* → *ref*.
Assumes inputs are pre-processed grayscale (e.g. via photometric.prepare).
"""
from __future__ import annotations

import math
from typing import Tuple

import cv2  # type: ignore
import numpy as np

from .config_loader import get_config

__all__ = ["rough_align"]


def rough_align(img_ref: np.ndarray, img_mov: np.ndarray) -> Tuple[float, float, float, float]:
    """Estimate rotation, scale, and translation using log-polar + phase correlation.

    Parameters
    ----------
    img_ref, img_mov : np.ndarray
        Single-channel uint8 images of same size.

    Returns
    -------
    angle_deg : float
        Rotation in **degrees** (positive = CCW) to apply to *mov*.
    scale : float
        Scaling factor to apply to *mov*.
    dx, dy : float
        Translation in pixels (after rotation+scale compensation) to apply to *mov*.
    """

    if img_ref.shape != img_mov.shape:
        raise ValueError("Images must have identical shape for rough alignment")

    h, w = img_ref.shape[:2]
    center = (w / 2.0, h / 2.0)

    # Windowing to reduce edge artefacts
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    ref32 = img_ref.astype(np.float32) * hann
    mov32 = img_mov.astype(np.float32) * hann

    # Log-polar transform
    base = get_config().alignment.rough.log_polar_base
    flags = cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS
    log_ref = cv2.warpPolar(ref32, (w, h), center, w / math.log(base), flags)
    log_mov = cv2.warpPolar(mov32, (w, h), center, w / math.log(base), flags)

    # Phase correlation in log-polar → (scale, angle)
    (shift_x, shift_y), _ = cv2.phaseCorrelate(log_ref, log_mov)
    # Convert shifts to angle / log-scale
    angle_rad = 2 * math.pi * shift_y / h
    angle_deg = math.degrees(angle_rad)

    # scale estimation: if log-polar was built with radius mapping factor
    #   u = M * log_base(r) where M = w / log(base)
    # then phase-correlation shift_x (pixels) corresponds to Δu → Δlog_base(r)
    #   Δlog_base(r) = shift_x / M = shift_x * log(base) / w
    # Therefore scale = base ** (shift_x / w)
    scale = base ** (shift_x / w)

    # Compensate rotation+scale on moving image
    M_rs = cv2.getRotationMatrix2D(center, angle_deg, scale)
    mov_rs = cv2.warpAffine(mov32, M_rs, (w, h), flags=cv2.INTER_LINEAR)

    # Final translation via phase correlation
    (dx, dy), _ = cv2.phaseCorrelate(ref32, mov_rs)

    return float(angle_deg), float(scale), float(dx), float(dy)
