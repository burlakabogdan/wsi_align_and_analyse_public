# -*- coding: utf-8 -*-
"""Mask-related helper utilities.

Currently provides:
    crop_to_mask(img, mask, margin=0.05)
        Crop the image so that the mask's bounding box is centred and padded
        by *margin* relative size (fraction of bbox size).

All functions keep the image and mask aligned (same top-left after crop) and
return the offset for downstream coordinate transforms.
"""
from __future__ import annotations

from typing import Tuple

import cv2  # type: ignore
import numpy as np

__all__ = ["crop_to_mask", "phase_shift_by_masks", "bbox_shift_by_masks", "border_shift_by_masks"]


def _bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    x0, y0 = xs.min(), ys.min()
    x1, y1 = xs.max(), ys.max()
    return int(x0), int(y0), int(x1), int(y1)


def crop_to_mask(
    img: np.ndarray,
    mask: np.ndarray,
    *,
    margin: float = 0.05,
):
    """Return (img_crop, mask_crop, offset_xy).

    *margin* – padding added around mask bbox, expressed as share of bbox
    size (0.05 → +5 % each side). Ensures some background for feature det.
    """
    h, w = mask.shape[:2]
    x0, y0, x1, y1 = _bbox_from_mask(mask)

    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    pad_x = int(bw * margin)
    pad_y = int(bh * margin)

    x0p = max(0, x0 - pad_x)
    y0p = max(0, y0 - pad_y)
    x1p = min(w, x1 + pad_x)
    y1p = min(h, y1 + pad_y)

    img_crop = img[y0p:y1p, x0p:x1p].copy()
    mask_crop = mask[y0p:y1p, x0p:x1p].copy()
    return img_crop, mask_crop, (x0p, y0p)


# -----------------------------------------------------------------------------
# Mask-to-mask phase correlation for pure translation alignment
# -----------------------------------------------------------------------------
import cv2 as _cv2
import numpy as _np


def phase_shift_by_masks(ref_mask: _np.ndarray,
                         mov_mask: _np.ndarray,
                         *,
                         blur_sigma: float = 4.0) -> tuple[float, float]:
    """Estimate (dx, dy) shift between two binary masks using phase correlation.

    Parameters
    ----------
    ref_mask : np.ndarray
        Reference binary mask (non-zero => tissue).
    mov_mask : np.ndarray
        Moving binary mask (same size as *ref_mask*).
    blur_sigma : float, optional
        Sigma for GaussianBlur applied before FFT to emphasise edges and
        suppress ringing. The kernel size is derived automatically.

    Returns
    -------
    (dx, dy) : tuple[float, float]
        Sub-pixel shift that must be **added** to *mov_mask* coordinates to
        align it with *ref_mask* (i.e. positive dx => move right).
    """
    if ref_mask.shape != mov_mask.shape:
        raise ValueError("Masks must have the same shape for phase correlation")

    # Convert to float32 edge maps
    ref = ref_mask.astype(_np.float32)
    mov = mov_mask.astype(_np.float32)

    # emphasise edges via slight blur then Sobel magnitude (optional)
    if blur_sigma > 0:
        k = int(blur_sigma * 3) | 1  # odd kernel
        ref = _cv2.GaussianBlur(ref, (k, k), blur_sigma)
        mov = _cv2.GaussianBlur(mov, (k, k), blur_sigma)

    shift, _ = _cv2.phaseCorrelate(ref, mov)
    dx, dy = shift  # cv2 returns (x, y)
    return dx, dy


# -----------------------------------------------------------------------------
# Simple bbox-based shift (align top-left corners of masks)
# -----------------------------------------------------------------------------

def bbox_shift_by_masks(ref_mask: np.ndarray, mov_mask: np.ndarray) -> tuple[int, int]:
    """Return integer (dx, dy) that aligns *mov_mask* to ref using mask centroids.

    Uses center of mass (centroid) instead of bbox corners for better accuracy
    with asymmetric tissue shapes. Positive dx -> move right.
    """
    import cv2
    
    # Calculate moments to find centroid (center of mass)
    M_ref = cv2.moments(ref_mask.astype(np.uint8))
    M_mov = cv2.moments(mov_mask.astype(np.uint8))
    
    # Calculate centroids
    if M_ref["m00"] > 0 and M_mov["m00"] > 0:
        cx_ref = int(M_ref["m10"] / M_ref["m00"])
        cy_ref = int(M_ref["m01"] / M_ref["m00"])
        cx_mov = int(M_mov["m10"] / M_mov["m00"])
        cy_mov = int(M_mov["m01"] / M_mov["m00"])
        
        dx = cx_ref - cx_mov
        dy = cy_ref - cy_mov
    else:
        # Fallback to bbox if moments fail
        x0_r, y0_r, *_ = _bbox_from_mask(ref_mask)
        x0_m, y0_m, *_ = _bbox_from_mask(mov_mask)
        dx = x0_r - x0_m
        dy = y0_r - y0_m

    return dx, dy


# -----------------------------------------------------------------------------
# Border-band phase correlation shift (align narrow polygons around edges)
# -----------------------------------------------------------------------------

def _mask_band(mask: np.ndarray, width: int = 4) -> np.ndarray:
    """Return narrow binary band of *width* pixels along mask edge."""
    k = width * 2 + 1
    kernel = np.ones((k, k), np.uint8)
    gradient = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
    return gradient > 0


def border_shift_by_masks(ref_mask: np.ndarray,
                          mov_mask: np.ndarray,
                          *,
                          width: int = 4,
                          blur_sigma: float = 0.0) -> tuple[float, float]:
    """Estimate shift using phase correlation of narrow edge bands.

    Parameters
    ----------
    ref_mask, mov_mask : binary masks (same size)
    width : half-width of the edge band in pixels (default 4 ⇒ band ~9 px)
    blur_sigma : optional Gaussian blur applied to bands before FFT
    Returns (dx, dy) shift to add to mov coordinates.
    """
    if ref_mask.shape != mov_mask.shape:
        raise ValueError("Masks must have the same shape for border shift")

    ref_band = _mask_band(ref_mask, width)
    mov_band = _mask_band(mov_mask, width)

    ref = ref_band.astype(np.float32)
    mov = mov_band.astype(np.float32)

    if blur_sigma > 0:
        k = int(blur_sigma * 3) | 1
        ref = cv2.GaussianBlur(ref, (k, k), blur_sigma)
        mov = cv2.GaussianBlur(mov, (k, k), blur_sigma)

    shift, _ = cv2.phaseCorrelate(ref, mov)
    dx, dy = shift
    return dx, dy
