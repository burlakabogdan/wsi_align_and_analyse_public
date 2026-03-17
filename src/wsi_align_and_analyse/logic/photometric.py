"""Photometric preprocessing utilities.

This module converts RGB thumbnails to stain-enhanced grayscale images
suitable for further alignment steps. Currently optimised for DAB-stained
slides as per technical specification.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import numpy as np
import cv2  # type: ignore

from .config_loader import get_config

__all__ = ["prepare"]

# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------


def prepare(img: np.ndarray, *, stain: str | None = None) -> np.ndarray:  # noqa: D401
    """Apply photometric preparation pipeline.

    Parameters
    ----------
    img : np.ndarray
        RGB uint8 image (H×W×3) – typically a thumbnail.
    stain : str | None, optional
        If 'dab' – use DAB-optimised color-deconvolution pipeline.
        If None or any other value – use generic stain-agnostic pipeline based on
        CLAHE-enhanced grayscale. This is robust for blue/red chromogens.

    Returns
    -------
    np.ndarray
        Single-channel uint8 image after photometric enhancement.
    """

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("prepare: expected RGB image")

    cfg = get_config().photometric

    if stain is None or stain.lower() not in {"dab"}:
        # ------------------------------------------------------------------
        # GENERIC STAIN-AGNOSTIC PIPELINE
        # ------------------------------------------------------------------
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # local contrast
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        proc = clahe.apply(gray)

        # light blur to suppress noise
        proc = cv2.GaussianBlur(proc, (0, 0), sigmaX=0.8, sigmaY=0.8)

        return proc.astype(np.uint8)

    # 1) Convert to Optical Density (OD)
    od = _rgb_to_od(img, eps=cfg.od_epsilon)

    # 2) Extract DAB channel via color deconvolution matrix
    dab_od = _extract_stain_od(od, cfg.deconv_matrix, stain="dab")

    # 3) Post-processing – morphological ops & contrast enhancement
    proc = dab_od.copy()

    if cfg.morph_open_size > 0:
        k = cfg.morph_open_size
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        proc = cv2.morphologyEx(proc, cv2.MORPH_OPEN, kernel)

    if cfg.morph_close_size > 0:
        k = cfg.morph_close_size
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        proc = cv2.morphologyEx(proc, cv2.MORPH_CLOSE, kernel)

    # 4) CLAHE for local contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    proc = clahe.apply(proc)

    # 5) Gaussian smoothing
    proc = cv2.GaussianBlur(proc, (0, 0), sigmaX=1.0, sigmaY=1.0)

    # 6) Final normalisation to uint8 range
    proc = cv2.normalize(proc, None, 0, 255, cv2.NORM_MINMAX)
    return proc.astype(np.uint8)


# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------


def _rgb_to_od(rgb: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Convert RGB uint8 → optical density float32 array."""
    rgb_norm = (rgb.astype(np.float32) + 1.0) / 256.0  # avoid log(0)
    od = -np.log(rgb_norm + eps)
    return od


def _extract_stain_od(od: np.ndarray, deconv_matrix: list[list[float]], *, stain: str) -> np.ndarray:
    """Perform color deconvolution and return OD image of requested stain."""
    # By config convention: rows correspond to H, DAB, Residual (length 3 each)
    stain_idx = {"dab": 1}[stain]

    M = np.asarray(deconv_matrix, dtype=np.float32)  # shape (3,3)
    if M.shape != (3, 3):
        raise ValueError("deconv_matrix must be 3x3")

    # Normalise rows to unit length
    M_norm = M / np.linalg.norm(M, axis=1, keepdims=True)
    stain_matrix = M_norm.T  # columns are vectors

    try:
        inv = np.linalg.inv(stain_matrix)
    except np.linalg.LinAlgError:
        raise ValueError("deconv_matrix is singular, cannot invert for deconvolution")

    h, w, _ = od.shape
    flat = od.reshape(-1, 3)
    stains = flat @ inv  # shape (N,3)
    stain_od = stains[:, stain_idx]
    stain_od = stain_od.reshape(h, w)

    # Convert to uint8-like scale for further processing (0-255 ≈ low-high OD)
    stain_uint8 = cv2.normalize(stain_od, None, 0, 255, cv2.NORM_MINMAX)
    return stain_uint8.astype(np.uint8)
