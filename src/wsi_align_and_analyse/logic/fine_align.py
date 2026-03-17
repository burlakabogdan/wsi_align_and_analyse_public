"""Fine affine alignment using feature matching (SIFT/AKAZE).

Public API
----------
    fine_affine(img_ref, img_mov, rough=None) -> tuple[float, ...]

Both *img_ref* and *img_mov* are RGB or grayscale NumPy arrays (uint8).
If *rough* is given as (angle_deg, scale, dx, dy), the moving image is
pre-warped by this rough transform before feature detection.  This greatly
improves robustness.

The function detects keypoints with SIFT (if available) or AKAZE (fallback),
performs FLANN + Lowe-ratio matching and robustly estimates an affine matrix
with RANSAC via cv2.estimateAffine2D.

Returns
-------
Six floats (m00, m01, m02, m10, m11, m12).  Identity matrix is returned on
failure.
"""
from __future__ import annotations

from typing import Tuple, Sequence, Optional
import logging

import cv2  # type: ignore
import numpy as np

__all__ = ["fine_affine"]

log = logging.getLogger(__name__)


def _choose_detector(detector: str = "auto", max_features: int = 8000):
    """Return feature *detector* (cv2.Feature2D) and corresponding *norm_type*.

    Parameters
    ----------
    detector : {'auto', 'sift', 'orb'}
        * auto – prefer SIFT if available, fallback ORB/AKAZE.
        * sift – force SIFT (requires opencv-contrib).
        * orb  – force ORB (robust on low-contrast blue/red chromogen slides).
    max_features : int
        Desired upper bound for number of keypoints (passed to detector).
    """
    detector = detector.lower()

    if detector == "sift" or (detector == "auto" and hasattr(cv2, "SIFT_create")):
        det = cv2.SIFT_create(nfeatures=max_features)
        norm = cv2.NORM_L2
    elif detector == "orb":
        det = cv2.ORB_create(nfeatures=max_features, fastThreshold=5)
        norm = cv2.NORM_HAMMING
    else:  # auto fallback – AKAZE
        det = cv2.AKAZE_create()
        norm = cv2.NORM_HAMMING

    return det, norm


def _prewarp(img: np.ndarray, rough: Sequence[float] | None):
    if rough is None:
        return img.copy()
    angle, scale, dx, dy = rough
    h, w = img.shape[:2]
    centre = (w / 2.0, h / 2.0)
    M_rs = cv2.getRotationMatrix2D(centre, angle, scale)
    M_rs[:, 2] += (dx, dy)
    return cv2.warpAffine(img, M_rs, (w, h), flags=cv2.INTER_LINEAR)


def fine_affine(
    img_ref: np.ndarray,
    img_mov: np.ndarray,
    *,
    mask_ref: np.ndarray | None = None,
    mask_mov: np.ndarray | None = None,
    max_features: int = 15000,
    detector: str = "auto",
    ransac_thresh: float = 4.0,
    ransac_iters: int = 5000,
    remove_scale: bool = True,
) -> Tuple[float, float, float, float, float, float]:
    """Estimate 2×3 affine matrix that maps *img_mov* to *img_ref*."""

    # Ensure grayscale
    g_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY) if img_ref.ndim == 3 else img_ref
    g_mov = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY) if img_mov.ndim == 3 else img_mov

    # The moving image and mask are now expected to be pre-warped.
    g_mov_warped = g_mov
    mask_mov_warped = mask_mov

    detector, norm_type = _choose_detector(detector=detector, max_features=max_features)

    # ------------------------------------------------------------------
    # Mask sanitisation helper
    # Ensures: single-channel, uint8, values {0,255}, same H×W as image.
    # ------------------------------------------------------------------
    def _sanitize_mask(m: Optional[np.ndarray], target_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        if m is None:
            return None
        # Convert to uint8 {0,255}
        m = (m > 0).astype(np.uint8) * 255
        # Resize if needed
        if m.shape != target_shape:
            m = cv2.resize(m, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
        return m

    mask_ref = _sanitize_mask(mask_ref, g_ref.shape)
    # The mask is already warped, but we still need to ensure it's in the correct format.
    mask_mov_warped = _sanitize_mask(mask_mov_warped, g_mov_warped.shape)

    # Safety: if sanitised mask ends up empty, ignore it to avoid OpenCV errors
    if mask_ref is not None and np.count_nonzero(mask_ref) == 0:
        mask_ref = None
    if mask_mov_warped is not None and np.count_nonzero(mask_mov_warped) == 0:
        mask_mov_warped = None

    # Detect keypoints in both images, constrained to masks
    log.debug(f"SIFT detect on ref ({g_ref.shape}) with mask ({mask_ref.shape if mask_ref is not None else 'None'})...")
    kp_ref, des_ref = detector.detectAndCompute(g_ref, mask_ref)
    log.debug(f"Found {len(kp_ref) if kp_ref else 0} keypoints in reference image")
    
    log.debug(f"SIFT detect on mov ({g_mov_warped.shape}) with mask ({mask_mov_warped.shape if mask_mov_warped is not None else 'None'})...")
    kp_mov, des_mov = detector.detectAndCompute(g_mov_warped, mask_mov_warped)
    log.debug(f"Found {len(kp_mov) if kp_mov else 0} keypoints in moving image")

    if des_ref is None or des_mov is None or len(des_ref) < 2 or len(des_mov) < 2:
        log.warning("Not enough features found to match.")
        return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0

    # FLANN params depend on descriptor type
    if norm_type == cv2.NORM_L2:
        index_params = dict(algorithm=1, trees=5)  # KD-tree
    else:
        index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
    search_params = dict(checks=32)
    matcher = cv2.FlannBasedMatcher(index_params, search_params)

    try:
        knn = matcher.knnMatch(des_ref, des_mov, k=2)
    except cv2.error:
        # Fallback to brute-force if FLANN not compiled for L2/Hamming
        matcher = cv2.BFMatcher(norm_type, crossCheck=False)
        knn = matcher.knnMatch(des_ref, des_mov, k=2)

    good = [m for m, n in knn if m.distance < 0.75 * n.distance]
    log.debug(f"Found {len(good)} good matches (Lowe ratio test)")

    if len(good) < 4:
        log.warning("Not enough good matches found (< 4)")
        return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0

    pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in good])
    pts_mov = np.float32([kp_mov[m.trainIdx].pt for m in good])

    if remove_scale:
        # Use cv2.estimateAffine2D with fullAffine=False for rigid transform
        # (rotation + translation ONLY, no scaling)
        # This is better than modifying similarity transform post-hoc
        log.debug("Estimating RIGID transform (rotation + translation only)")
        M, inliers = cv2.estimateAffine2D(
            pts_mov,
            pts_ref,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=ransac_iters,
            confidence=0.995,
            refineIters=10,
            # Note: fullAffine parameter removed in OpenCV 4.x
            # Instead we'll validate and constrain the result
        )
        if M is None:
            log.warning("RANSAC failed to find transform")
            return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0
        
        inlier_count = np.sum(inliers) if inliers is not None else 0
        log.debug(f"RANSAC: {inlier_count} inliers out of {len(good)} matches ({100*inlier_count/len(good):.1f}%)")
        
        m00, m01, m02, m10, m11, m12 = M.flatten()
        
        # Extract rotation and remove any scale/shear
        # For proper rigid: m00=cos(θ), m01=-sin(θ), m10=sin(θ), m11=cos(θ)
        # Use SVD to extract pure rotation
        R = np.array([[m00, m01], [m10, m11]])
        U, S, Vt = np.linalg.svd(R)
        R_rigid = U @ Vt  # Pure rotation matrix
        
        m00_new, m01_new = R_rigid[0, :]
        m10_new, m11_new = R_rigid[1, :]
        
        angle = np.arctan2(m10_new, m00_new)
        angle_deg = np.degrees(angle)
        
        # CRITICAL: For very small rotations (<0.5°), set rotation to zero
        # Small rotations around (0,0) cause visible diagonal shifts for large images
        # that are not worth the minimal alignment improvement
        if abs(angle_deg) < 0.5:
            log.debug(f"Rotation {angle_deg:.2f}° is very small, ignoring rotation (setting to 0°)")
            m00_new, m01_new = 1.0, 0.0
            m10_new, m11_new = 0.0, 1.0
            angle_deg = 0.0
        
        log.debug(f"Rigid transform: rotation={angle_deg:.2f}°, translation=[{m02:.1f}, {m12:.1f}]")
        log.debug(f"Matrix: [{m00_new:.6f}, {m01_new:.6f}, {m02:.1f}]")
        log.debug(f"        [{m10_new:.6f}, {m11_new:.6f}, {m12:.1f}]")
        
        return float(m00_new), float(m01_new), float(m02), float(m10_new), float(m11_new), float(m12)
    else:
        # Use estimateAffinePartial2D for similarity transform
        # (rotation + uniform scale + translation)
        log.debug("Estimating SIMILARITY transform (rotation + scale + translation)")
        M, inliers = cv2.estimateAffinePartial2D(
            pts_mov,
            pts_ref,
            ransacReprojThreshold=ransac_thresh,
            maxIters=ransac_iters,
            confidence=0.995,
            refineIters=10,
        )
        if M is None:
            log.warning("RANSAC failed to find transform")
            return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0
        
        inlier_count = np.sum(inliers) if inliers is not None else 0
        log.debug(f"RANSAC: {inlier_count} inliers out of {len(good)} matches ({100*inlier_count/len(good):.1f}%)")
        
        m00, m01, m02, m10, m11, m12 = M.flatten()
        scale = np.sqrt(m00**2 + m10**2)
        angle = np.arctan2(m10, m00)
        log.debug(f"Similarity transform: scale={scale:.4f}, rotation={np.degrees(angle):.2f}°, translation=[{m02:.1f}, {m12:.1f}]")
        log.debug(f"Matrix: [{m00:.4f}, {m01:.4f}, {m02:.1f}]")
        log.debug(f"        [{m10:.4f}, {m11:.4f}, {m12:.1f}]")
        
        return float(m00), float(m01), float(m02), float(m10), float(m11), float(m12)
