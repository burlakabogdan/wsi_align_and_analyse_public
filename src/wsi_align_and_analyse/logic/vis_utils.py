# -*- coding: utf-8 -*-
"""Visualization helpers (adaptive window sizing).

imshow_auto(name, img, *, max_dim=1000):
    Show *img* in a resizable OpenCV window scaled so the longest side
    does not exceed *max_dim* pixels. Maintains aspect ratio. If the image
    is already small, shows it as-is.
"""
from __future__ import annotations

import cv2  # type: ignore
import numpy as np

__all__ = ["imshow_auto", "to_bgr"]


def imshow_auto(name: str, img: np.ndarray, *, max_dim: int = 1000):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imshow(name, img)


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Convert RGB image (as returned by libvips/slide loaders) to BGR for OpenCV display.

    OpenSlide/libvips typically supply thumbnails in RGB order, while OpenCV
    display (`imshow`) expects BGR.  This helper avoids brownish colour shifts.
    If the image appears already correct (heuristic check on shape), the
    function still performs the conversion – it is idempotent for grayscale
    arrays.
    """
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img
