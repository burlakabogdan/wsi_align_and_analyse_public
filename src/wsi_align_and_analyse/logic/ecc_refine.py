# -*- coding: utf-8 -*-
"""ECC-based sub-pixel refinement of affine transform.

Functions
~~~~~~~~~
refine_affine(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    init_M: np.ndarray,
    *,
    ref_mask: Optional[np.ndarray] = None,
    mov_mask: Optional[np.ndarray] = None,
    eps: float = 1e-5,
    iters: int = 50,
    margin: float = 0.05,
    ref_label: str = "ref",
    mov_label: str = "mov",
) -> np.ndarray
    Refines 2×3 affine matrix using cv2.findTransformECC.

Notes
-----
OpenCV ECC expects both images to be single-channel, CV_32F, same size.
We therefore first warp *mov_gray* with *init_M* to the reference frame, then
run ECC to estimate residual affine and left-multiply it onto *init_M*.
"""
from __future__ import annotations

from typing import Optional

import cv2  # type: ignore
import numpy as np
from .vis_utils import imshow_auto

__all__ = ["refine_affine"]

def refine_affine(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    init_M: np.ndarray,
    *,
    ref_mask: Optional[np.ndarray] = None,
    mov_mask: Optional[np.ndarray] = None,
    eps: float = 1e-5,
    iters: int = 50,
    margin: float = 0.05,
    ref_label: str = "ref",
    mov_label: str = "mov",
) -> np.ndarray:
    if ref_gray.ndim != 2 or mov_gray.ndim != 2:
        raise ValueError("Images must be single-channel grayscale")
    if ref_gray.shape != mov_gray.shape:
        raise ValueError("Images must be the same size for ECC")

    # ------------------------------------------------------------------
    # 1. Warp moving image & mask with initial affine so they are roughly aligned
    h, w = ref_gray.shape
    mov_warp = cv2.warpAffine(mov_gray, init_M, (w, h))

    common_mask = None
    if ref_mask is not None and mov_mask is not None:
        mov_mask_warp = cv2.warpAffine((mov_mask > 0).astype(np.uint8) * 255, init_M, (w, h)) > 0
        common_mask = (ref_mask > 0) & mov_mask_warp

        # debug: overlap stats & quick visualisation
        overlap_pct = 100.0 * np.sum(common_mask) / (np.sum(ref_mask) + 1e-6)
        print(f"[DEBUG] mask overlap {overlap_pct:.1f}%")

        # create translucent overlay for visual check
        try:
            dbg = cv2.cvtColor(ref_gray, cv2.COLOR_GRAY2BGR)

            # overlay intersection as translucent yellow
            yellow = (0, 255, 255)
            dbg[common_mask] = dbg[common_mask] * 0.4 + np.array(yellow, dtype=np.uint8) * 0.6

            # draw mask outlines in distinct colors
            def draw_outline(mask: np.ndarray, color: tuple[int, int, int]):
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(dbg, contours, -1, color, 2)

            draw_outline(ref_mask > 0, (0, 255, 0))   # green for ref
            draw_outline(mov_mask_warp, (0, 0, 255))  # red for warped mov

            # legend
            cv2.putText(dbg, f"GREEN: {ref_label}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(dbg, f"RED: {mov_label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(dbg, "YELLOW: overlap", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, yellow, 2)
            imshow_auto("mask overlap", dbg, max_dim=1200)
            cv2.waitKey(1)
        except cv2.error:
            pass  # headless environment

        # if too small, skip ECC
        if np.sum(common_mask) < 0.05 * np.sum(ref_mask):
            print("[WARN] ECC skipped: too little overlap between masks")
            return init_M.astype(np.float32)

        # crop to bbox of common mask to speed up ECC & focus on tissue
        ys, xs = np.nonzero(common_mask)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        pad_x, pad_y = int(bw * margin), int(bh * margin)
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(w, x1 + pad_x)
        y1 = min(h, y1 + pad_y)

        ref_crop = ref_gray[y0:y1, x0:x1]
        mov_crop = mov_warp[y0:y1, x0:x1]
        mask_crop = common_mask[y0:y1, x0:x1]

    else:
        # use full frame
        ref_crop = ref_gray
        mov_crop = mov_warp
        mask_crop = None
        x0 = y0 = 0

    # ECC expects float32 [0,1]
    ref_f = ref_crop.astype(np.float32) / 255.0
    mov_f = mov_crop.astype(np.float32) / 255.0

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)

    warp_res = np.eye(2, 3, dtype=np.float32)  # residual within patch
    try:
        cc, warp_res = cv2.findTransformECC(
            ref_f,
            mov_f,
            warp_res,
            motionType=cv2.MOTION_AFFINE,
            criteria=criteria,
            inputMask=mask_crop.astype(np.uint8) if mask_crop is not None else None,
            gaussFiltSize=5,
        )
    except cv2.error as e:
        print("[WARN] ECC refinement failed:", e)
        return init_M.astype(np.float32)

    # convert warp_res (patch coords) to global coords
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float32)
    T_inv = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float32)
    warp_res3 = np.vstack([warp_res, [0, 0, 1]])
    warp_global3 = T_inv @ warp_res3 @ T

    refined3 = warp_global3 @ np.vstack([init_M, [0, 0, 1]])
    return refined3[:2].astype(np.float32)
