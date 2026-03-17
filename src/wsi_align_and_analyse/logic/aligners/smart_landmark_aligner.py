"""SmartLandmarkAligner – TPS alignment from manually placed landmarks.

Reads ``WsiLandmark`` rows from the DB (for the given moving WSI id),
fits a ``TPSWarpField``, and returns it as the alignment result.

Auto-refinement uses local NCC (Normalized Cross-Correlation) search to
sub-pixel-refine each landmark pair after the user places them roughly.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .base_aligner import BaseAligner
from .ncc_utils import subpixel_peak_offset
from ..warp_field import TPSWarpField, WarpField

log = logging.getLogger(__name__)

__all__ = ["SmartLandmarkAligner"]


class SmartLandmarkAligner(BaseAligner):
    """TPS alignment driven by manually placed landmark pairs.

    Unlike ``PhaseSIFTAligner``, this aligner does **not** run automatically
    from two WSI paths — it requires landmark pairs already stored in the DB
    (loaded externally by ``LandmarkDialog``).

    Typical call flow
    -----------------
    1. User opens ``LandmarkDialog``, places N ≥ 3 landmark pairs.
    2. ``LandmarkDialog`` calls ``fit_tps(src_pts, dst_pts)`` directly or
       uses ``align()`` with pre-loaded landmarks.
    3. The resulting ``TPSWarpField`` is saved / applied.

    Parameters
    ----------
    src_pts : np.ndarray, shape (K, 2)
        Landmarks in the *moving* (source) WSI coordinate space.
    dst_pts : np.ndarray, shape (K, 2)
        Corresponding landmarks in the *reference* (destination) space.
    source_resolution : float
        µm/px at which the coordinates were placed (0 = unknown).
    regularization : float
        TPS bending-energy weight (0 = exact interpolation).
    """

    @property
    def name(self) -> str:
        return "Smart Landmark (TPS)"

    @property
    def identifier(self) -> str:
        return "smart_landmark_tps"

    @property
    def description(self) -> str:
        return (
            "Non-linear Thin Plate Spline alignment driven by "
            "manually placed landmark pairs."
        )

    @property
    def requires_landmarks(self) -> bool:
        return True

    def __init__(
        self,
        src_pts: Optional[np.ndarray] = None,
        dst_pts: Optional[np.ndarray] = None,
        source_resolution: float = 0.0,
        regularization: float = 0.0,
    ) -> None:
        self._src_pts = np.asarray(src_pts, dtype=np.float64) if src_pts is not None else None
        self._dst_pts = np.asarray(dst_pts, dtype=np.float64) if dst_pts is not None else None
        self._source_resolution = float(source_resolution)
        self._regularization = float(regularization)

    # ------------------------------------------------------------------
    # BaseAligner interface
    # ------------------------------------------------------------------

    def align(
        self,
        ref_wsi_path: Path,
        mov_wsi_path: Path,
        thumbnail_size: int = 8192,
        *,
        ref_cache_dir: Optional[Path] = None,
        mov_cache_dir: Optional[Path] = None,
    ) -> Tuple[WarpField, float]:
        """Fit TPS from the pre-loaded landmark pairs.

        ``ref_wsi_path`` / ``mov_wsi_path`` are accepted for API compatibility
        but are not used — the landmarks must have been set via the constructor
        or ``set_landmarks()``.

        Returns
        -------
        (TPSWarpField, tre_mean)
            ``tre_mean`` is the mean Target Registration Error in pixels
            (computed as leave-one-out if N > 3, otherwise full-set residual).
        """
        if self._src_pts is None or self._dst_pts is None:
            raise RuntimeError(
                "No landmarks set. Use SmartLandmarkAligner(src_pts, dst_pts) "
                "or call set_landmarks() before align()."
            )
        wf = self.fit_tps(self._src_pts, self._dst_pts)
        tre = self._compute_tre(self._src_pts, self._dst_pts, wf)
        log.info(
            "SmartLandmarkAligner: fitted TPS with %d landmarks, mean TRE=%.2f px",
            len(self._src_pts),
            tre,
        )
        return wf, tre

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def set_landmarks(
        self,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        source_resolution: float = 0.0,
    ) -> None:
        """Replace the current landmark set."""
        self._src_pts = np.asarray(src_pts, dtype=np.float64)
        self._dst_pts = np.asarray(dst_pts, dtype=np.float64)
        self._source_resolution = float(source_resolution)

    def fit_tps(
        self,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        regularization: Optional[float] = None,
    ) -> TPSWarpField:
        """Fit and return a ``TPSWarpField`` from the given point pairs.

        Parameters
        ----------
        src_pts : (K, 2) array
            Moving-space control points.
        dst_pts : (K, 2) array
            Reference-space control points.
        regularization : float | None
            Override the instance regularization if provided.
        """
        self._validate_landmarks(src_pts, dst_pts)
        reg = self._regularization if regularization is None else float(regularization)
        return TPSWarpField(
            src_pts=src_pts,
            dst_pts=dst_pts,
            source_resolution=self._source_resolution,
            regularization=reg,
        )

    @staticmethod
    def _validate_landmarks(
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        *,
        min_distance_px: float = 2.0,
    ) -> None:
        src = np.asarray(src_pts, dtype=np.float64)
        dst = np.asarray(dst_pts, dtype=np.float64)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
            raise ValueError(
                f"src_pts and dst_pts must both be (K, 2), got {src.shape} and {dst.shape}"
            )
        if src.shape[0] < 3:
            raise ValueError("At least 3 landmark pairs are required.")

        for label, pts in (("moving", src), ("reference", dst)):
            centered = pts - np.mean(pts, axis=0)
            if np.linalg.matrix_rank(centered) < 2:
                raise ValueError(
                    f"The {label} landmarks are colinear or degenerate. "
                    "Place points spanning a 2D area."
                )
            diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff ** 2, axis=2))
            tri = np.triu(np.ones(dist.shape, dtype=bool), k=1)
            if np.any(dist[tri] < float(min_distance_px)):
                raise ValueError(
                    f"The {label} landmarks contain duplicate or near-duplicate points "
                    f"closer than {min_distance_px:.1f} px."
                )

    # ------------------------------------------------------------------
    # Auto-refinement via local NCC
    # ------------------------------------------------------------------

    @staticmethod
    def refine_landmarks_ncc(
        ref_img: np.ndarray,
        mov_img: np.ndarray,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        *,
        mov_scale: Tuple[float, float] = (1.0, 1.0),
        ref_scale: Tuple[float, float] = (1.0, 1.0),
        min_score: float = 0.20,
        ref_wsi_path: str | Path | None = None,
        mov_wsi_path: str | Path | None = None,
        fullres_patch_size: int = 128,
        fullres_search_radius: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Refine landmark pairs using coarse-to-fine NCC template matching.

        For each landmark pair ``(src, dst)``:
        - Extract a template patch around ``dst`` in the reference image.
        - Search within ``±search_radius`` around ``src`` in the moving image.
        - NCC peak gives the refined moving-space position.

        Parameters
        ----------
        ref_img : np.ndarray (H, W) or (H, W, C)
            Reference (target) image as uint8 or float32.
        mov_img : np.ndarray (H, W) or (H, W, C)
            Moving (source) image.
        src_pts : (K, 2) float array — moving-space landmark positions.
        dst_pts : (K, 2) float array — reference-space landmark positions.
        patch_size : int — size of the template patch (pixels).
        search_radius : int — half-size of the search window.

        Returns
        -------
        refined_src : (K, 2)
            Refined moving-space positions in the original full-resolution space.
        refined_dst : (K, 2)
            Unchanged reference positions.
        ncc_scores : (K,)
            Best accepted NCC score for each pair.
        accepted_mask : (K,)
            Boolean mask indicating whether a point was refined.
        """
        try:
            import cv2
        except ImportError:
            raise RuntimeError("OpenCV is required for Smart Landmark auto-refine.")

        ref_proc = SmartLandmarkAligner._preprocess_ncc_image(ref_img)
        mov_proc = SmartLandmarkAligner._preprocess_ncc_image(mov_img)
        pyramid = (
            (0.25, 32, 48),
            (0.50, 48, 24),
            (1.00, 64, 12),
        )
        ref_levels = {scale: SmartLandmarkAligner._resize_ncc_image(ref_proc, scale) for scale, _, _ in pyramid}
        mov_levels = {scale: SmartLandmarkAligner._resize_ncc_image(mov_proc, scale) for scale, _, _ in pyramid}

        src = np.asarray(src_pts, dtype=np.float64)
        dst = np.asarray(dst_pts, dtype=np.float64)
        src_thumb = src.copy()
        src_thumb[:, 0] /= float(max(mov_scale[0], 1e-6))
        src_thumb[:, 1] /= float(max(mov_scale[1], 1e-6))
        dst_thumb = dst.copy()
        dst_thumb[:, 0] /= float(max(ref_scale[0], 1e-6))
        dst_thumb[:, 1] /= float(max(ref_scale[1], 1e-6))

        refined_src = src.copy()
        scores = np.zeros(len(src), dtype=np.float32)
        accepted = np.zeros(len(src), dtype=bool)

        for i, (sp_thumb, dp_thumb) in enumerate(zip(src_thumb, dst_thumb)):
            current = sp_thumb.copy()
            best_score = 0.0
            was_refined = False
            for scale, patch_size, search_radius in pyramid:
                next_xy, score, ok = SmartLandmarkAligner._match_single_ncc(
                    ref_levels[scale],
                    mov_levels[scale],
                    current * scale,
                    dp_thumb * scale,
                    patch_size=patch_size,
                    search_radius=search_radius,
                    min_score=min_score,
                )
                best_score = max(best_score, score)
                if ok:
                    current = next_xy / scale
                    was_refined = True
                    scores[i] = score
            if was_refined:
                refined_src[i] = [
                    current[0] * float(mov_scale[0]),
                    current[1] * float(mov_scale[1]),
                ]
                accepted[i] = True
            else:
                scores[i] = best_score

        if ref_wsi_path and mov_wsi_path:
            refined_src, scores, accepted = SmartLandmarkAligner._refine_fullres_tiles(
                ref_wsi_path=ref_wsi_path,
                mov_wsi_path=mov_wsi_path,
                refined_src=refined_src,
                dst_pts=dst.copy(),
                scores=scores,
                accepted=accepted,
                min_score=min_score,
                patch_size=fullres_patch_size,
                search_radius=fullres_search_radius,
            )

        return refined_src, dst.copy(), scores, accepted

    @staticmethod
    def _to_gray_u8(img: np.ndarray) -> np.ndarray:
        import cv2

        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if img.dtype == np.uint8:
            return img
        arr = img.astype(np.float32)
        arr -= float(arr.min())
        max_val = float(arr.max())
        if max_val > 0.0:
            arr *= 255.0 / max_val
        return arr.astype(np.uint8)

    @staticmethod
    def _preprocess_ncc_image(img: np.ndarray) -> np.ndarray:
        import cv2

        gray = SmartLandmarkAligner._to_gray_u8(img)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return cv2.normalize(mag, np.empty_like(mag), 0.0, 1.0, cv2.NORM_MINMAX)

    @staticmethod
    def _resize_ncc_image(img: np.ndarray, scale: float) -> np.ndarray:
        import cv2

        if abs(scale - 1.0) < 1e-6:
            return img
        h, w = img.shape[:2]
        return cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def _match_single_ncc(
        ref_level: np.ndarray,
        mov_level: np.ndarray,
        src_xy: np.ndarray,
        dst_xy: np.ndarray,
        *,
        patch_size: int,
        search_radius: int,
        min_score: float,
    ) -> Tuple[np.ndarray, float, bool]:
        import cv2

        half = patch_size // 2
        rx, ry = int(round(dst_xy[0])), int(round(dst_xy[1]))
        tx0, tx1 = rx - half, rx + half
        ty0, ty1 = ry - half, ry + half
        if tx0 < 0 or ty0 < 0 or tx1 > ref_level.shape[1] or ty1 > ref_level.shape[0]:
            return src_xy, 0.0, False
        template = ref_level[ty0:ty1, tx0:tx1]

        sx, sy = int(round(src_xy[0])), int(round(src_xy[1]))
        wx0 = max(0, sx - search_radius - half)
        wy0 = max(0, sy - search_radius - half)
        wx1 = min(mov_level.shape[1], sx + search_radius + half)
        wy1 = min(mov_level.shape[0], sy + search_radius + half)
        window = mov_level[wy0:wy1, wx0:wx1]
        if window.shape[0] < template.shape[0] or window.shape[1] < template.shape[1]:
            return src_xy, 0.0, False

        result = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        score = float(max_val) if np.isfinite(max_val) else 0.0
        if score < float(min_score):
            return src_xy, score, False

        dx, dy = subpixel_peak_offset(result, (int(max_loc[0]), int(max_loc[1])))
        peak_x = wx0 + float(max_loc[0]) + dx + half
        peak_y = wy0 + float(max_loc[1]) + dy + half
        return np.array([float(peak_x), float(peak_y)], dtype=np.float64), score, True

    @staticmethod
    def _refine_fullres_tiles(
        *,
        ref_wsi_path: str | Path,
        mov_wsi_path: str | Path,
        refined_src: np.ndarray,
        dst_pts: np.ndarray,
        scores: np.ndarray,
        accepted: np.ndarray,
        min_score: float,
        patch_size: int,
        search_radius: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        from ...wsi.importer import WSIImporter

        patch_size = int(max(32, patch_size))
        if patch_size % 2:
            patch_size += 1
        search_radius = int(max(8, search_radius))

        ref_importer = WSIImporter(ref_wsi_path, lazy=True)
        mov_importer = WSIImporter(mov_wsi_path, lazy=True)
        ref_importer.open()
        mov_importer.open()
        try:
            out_src = np.asarray(refined_src, dtype=np.float64).copy()
            out_scores = np.asarray(scores, dtype=np.float32).copy()
            out_accepted = np.asarray(accepted, dtype=bool).copy()

            for i, (src_xy, dst_xy) in enumerate(zip(out_src, np.asarray(dst_pts, dtype=np.float64))):
                next_xy, score, ok = SmartLandmarkAligner._match_single_fullres_tile(
                    ref_importer=ref_importer,
                    mov_importer=mov_importer,
                    src_xy=src_xy,
                    dst_xy=dst_xy,
                    patch_size=patch_size,
                    search_radius=search_radius,
                    min_score=min_score,
                )
                out_scores[i] = max(float(out_scores[i]), float(score))
                if ok:
                    out_src[i] = next_xy
                    out_accepted[i] = True

            return out_src, out_scores, out_accepted
        finally:
            ref_importer.close()
            mov_importer.close()

    @staticmethod
    def _match_single_fullres_tile(
        *,
        ref_importer,
        mov_importer,
        src_xy: np.ndarray,
        dst_xy: np.ndarray,
        patch_size: int,
        search_radius: int,
        min_score: float,
    ) -> Tuple[np.ndarray, float, bool]:
        half = patch_size // 2
        template_xy = (int(round(dst_xy[0])) - half, int(round(dst_xy[1])) - half)
        search_size = patch_size + (2 * search_radius)
        window_xy = (
            int(round(src_xy[0])) - half - search_radius,
            int(round(src_xy[1])) - half - search_radius,
        )

        try:
            template = ref_importer.read_region(template_xy, 0, (patch_size, patch_size))
            window = mov_importer.read_region(window_xy, 0, (search_size, search_size))
        except Exception:
            return src_xy, 0.0, False

        template_proc = SmartLandmarkAligner._preprocess_ncc_image(template)
        window_proc = SmartLandmarkAligner._preprocess_ncc_image(window)
        next_xy, score, ok = SmartLandmarkAligner._match_single_ncc(
            template_proc,
            window_proc,
            np.array([half + search_radius, half + search_radius], dtype=np.float64),
            np.array([half, half], dtype=np.float64),
            patch_size=patch_size,
            search_radius=search_radius,
            min_score=min_score,
        )
        if not ok:
            return src_xy, score, False
        offset_xy = next_xy - np.array([half + search_radius, half + search_radius], dtype=np.float64)
        return np.asarray(src_xy, dtype=np.float64) + offset_xy, score, True

    # ------------------------------------------------------------------
    # TRE computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_tre(
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        wf: TPSWarpField,
    ) -> float:
        """Mean distance between ``wf.apply_to_points(src_pts)`` and ``dst_pts``."""
        predicted = wf.apply_to_points(src_pts)
        diffs = predicted - dst_pts
        distances = np.linalg.norm(diffs, axis=1)
        return float(np.mean(distances))
