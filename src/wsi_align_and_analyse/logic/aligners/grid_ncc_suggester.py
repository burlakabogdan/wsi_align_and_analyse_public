"""GridNccSuggester – automatic dense landmark generation via NCC on a regular grid.

Generates landmark pairs by:
1. Placing a regular grid of candidate points on the moving (source) slide.
2. Using the affine matrix M to predict the corresponding reference positions.
3. Running NCC template matching (reuses SmartLandmarkAligner infrastructure)
   with a tight search window around M's prediction.
4. Filtering matches by NCC score and maximum allowed shift from M's prediction.
5. Iterative LOO-based outlier rejection to remove geometrically inconsistent pairs.

Result: a list of :class:`SuggestedLandmark` objects compatible with
``LandmarkDialog._suggested_pairs``.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np

from .ncc_utils import subpixel_peak_offset
from ..landmark_suggester import SuggestedLandmark
from ..warp_field import TPSWarpField

log = logging.getLogger(__name__)

__all__ = ["GridNccSuggester"]

# Pyramid used for grid NCC: smaller search radius than manual-refine
# because M already gives a good initial prediction.
# (scale, patch_size_thumb_px, search_radius_thumb_px)
_GRID_PYRAMID = (
    (0.25, 48, 16),
    (0.50, 64, 8),
    (1.00, 80, 4),
)


class GridNccSuggester:
    """Automatic grid-based NCC landmark suggester.

    All methods are static – this class is used as a namespace only.

    Typical call::

        pairs = GridNccSuggester.run(
            ref_img, mov_img, M_fullres,
            mov_scale=(sx, sy), ref_scale=(rx, ry),
        )
        dialog._suggested_pairs.extend(pairs)
        dialog._refresh_table()
    """

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    @staticmethod
    def run(
        ref_img: np.ndarray,
        mov_img: np.ndarray,
        M_fullres: np.ndarray,
        mov_scale: tuple[float, float],
        ref_scale: tuple[float, float],
        *,
        grid_rows: int = 12,
        grid_cols: int = 12,
        margin_frac: float = 0.05,
        ncc_min_score: float = 0.50,
        max_shift_px: float = 300.0,
        loo_outlier_factor: float = 2.0,
        regularization: float = 0.1,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> list[SuggestedLandmark]:
        """Run the full grid-NCC pipeline and return accepted landmark pairs.

        Parameters
        ----------
        ref_img : (H, W[, 3]) uint8
            Reference slide thumbnail (already loaded by LandmarkDialog).
        mov_img : (H, W[, 3]) uint8
            Moving slide thumbnail.
        M_fullres : (3, 3) float
            Affine matrix mapping moving full-resolution coords → reference
            full-resolution coords.  Equal to ``tgt_T_inv @ src_T`` from
            the transfer pipeline.
        mov_scale : (sx, sy)
            ``(fullres_px / thumb_px)`` for the moving thumbnail.
        ref_scale : (sx, sy)
            ``(fullres_px / thumb_px)`` for the reference thumbnail.
        grid_rows, grid_cols : int
            Grid dimensions.  Default 12×12 = 144 candidates.
        margin_frac : float
            Fraction of slide size to skip at each edge (avoids blank borders).
        ncc_min_score : float
            Minimum NCC score to accept a match (0–1).
        max_shift_px : float
            Maximum allowed deviation (full-res px) between the NCC-found
            moving position and the original grid point.  Rejects false matches.
        loo_outlier_factor : float
            LOO TRE threshold multiplier.  Points with LOO TRE >
            ``loo_outlier_factor × median`` are removed iteratively.
        regularization : float
            TPS regularization used inside LOO rejection.
        progress_cb : callable(done, total) | None
            Called after each NCC match to update a progress bar.

        Returns
        -------
        list[SuggestedLandmark]
            Accepted pairs in full-resolution coordinates, sorted by NCC score
            (descending).
        """
        try:
            import cv2  # noqa: F401 – checked early so caller gets a clear error
        except ImportError:
            raise RuntimeError(
                "OpenCV (cv2) is required for Grid NCC Auto-Landmarks. "
                "Install it with: pip install opencv-python-headless"
            )

        # ── Step 1: generate grid candidates (full-res moving coords) ────────
        src_pts = GridNccSuggester._generate_grid(
            mov_img, mov_scale, margin_frac, grid_rows, grid_cols
        )
        n_candidates = len(src_pts)
        log.info(
            "[GridNCC] Generated %d grid candidates (%dx%d) on moving slide",
            n_candidates, grid_rows, grid_cols,
        )

        # ── Step 2: predict reference positions using M ───────────────────────
        dst_pts = GridNccSuggester._apply_M(src_pts, M_fullres)

        # ── Step 3: NCC matching ──────────────────────────────────────────────
        refined_src, ncc_scores, ncc_accepted = GridNccSuggester._ncc_match_batch(
            ref_img, mov_img,
            src_pts, dst_pts,
            mov_scale, ref_scale,
            ncc_min_score=ncc_min_score,
            progress_cb=progress_cb,
        )

        # ── Step 4: filter by NCC score and max shift ─────────────────────────
        shift = np.linalg.norm(refined_src - src_pts, axis=1)
        keep = ncc_accepted & (shift <= max_shift_px)

        src_f  = refined_src[keep]
        dst_f  = dst_pts[keep]
        scores_f = ncc_scores[keep]

        log.info(
            "[GridNCC] After NCC + shift filter: %d / %d  "
            "(score<%.2f or shift>%.0fpx removed %d)",
            keep.sum(), n_candidates,
            ncc_min_score, max_shift_px,
            n_candidates - keep.sum(),
        )

        if len(src_f) < 3:
            log.warning(
                "[GridNCC] Too few matches (%d) after filtering — "
                "lower ncc_min_score or max_shift_px, or improve M alignment.",
                len(src_f),
            )
            return []

        # ── Step 5: iterative LOO outlier rejection ───────────────────────────
        src_f, dst_f, scores_f = GridNccSuggester._iterative_loo_rejection(
            src_f, dst_f, scores_f,
            regularization=regularization,
            outlier_factor=loo_outlier_factor,
        )

        log.info("[GridNCC] After LOO rejection: %d landmarks accepted", len(src_f))

        # ── Step 6: pack as SuggestedLandmark objects ─────────────────────────
        order = np.argsort(scores_f)[::-1]  # best NCC first
        result: list[SuggestedLandmark] = []
        for i in order:
            result.append(
                SuggestedLandmark(
                    ref_xy_fullres=(float(dst_f[i, 0]), float(dst_f[i, 1])),
                    mov_xy_fullres=(float(src_f[i, 0]), float(src_f[i, 1])),
                    detector_name="grid_ncc",
                    match_distance=0.0,
                    ncc_score=float(scores_f[i]),
                    ncc_refined=True,
                    inlier=True,
                )
            )
        return result

    # ------------------------------------------------------------------
    # Step 1 – grid generation
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_grid(
        mov_img: np.ndarray,
        mov_scale: tuple[float, float],
        margin_frac: float,
        rows: int,
        cols: int,
    ) -> np.ndarray:
        """Return (rows×cols, 2) array of full-res moving-slide coordinates."""
        th, tw = mov_img.shape[:2]
        sx, sy = float(mov_scale[0]), float(mov_scale[1])
        # Full-res slide dimensions
        W = tw * sx
        H = th * sy
        mx = W * margin_frac
        my = H * margin_frac
        xs = np.linspace(mx, W - mx, cols)
        ys = np.linspace(my, H - my, rows)
        grid_x, grid_y = np.meshgrid(xs, ys)
        return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).astype(np.float64)

    # ------------------------------------------------------------------
    # Step 2 – affine prediction
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_M(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Apply 3×3 affine M to (N, 2) points → (N, 2)."""
        ones = np.ones((len(pts), 1))
        return (M @ np.hstack([pts, ones]).T)[:2].T

    # ------------------------------------------------------------------
    # Step 3 – NCC batch matching
    # ------------------------------------------------------------------

    @staticmethod
    def _ncc_match_batch(
        ref_img: np.ndarray,
        mov_img: np.ndarray,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        mov_scale: tuple[float, float],
        ref_scale: tuple[float, float],
        *,
        ncc_min_score: float,
        progress_cb: Optional[Callable[[int, int], None]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run multi-scale NCC for each grid candidate.

        Returns
        -------
        refined_src : (N, 2) – NCC-refined moving positions (full-res)
        ncc_scores  : (N,) float
        accepted    : (N,) bool  – True if NCC score ≥ ncc_min_score
        """
        import cv2

        def _to_gray_u8(img: np.ndarray) -> np.ndarray:
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            if img.dtype == np.uint8:
                return img
            arr = img.astype(np.float32)
            arr -= float(arr.min())
            mx = float(arr.max())
            if mx > 0:
                arr *= 255.0 / mx
            return arr.astype(np.uint8)

        def _preprocess(img: np.ndarray) -> np.ndarray:
            gray = _to_gray_u8(img)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy)
            return cv2.normalize(mag, None, 0.0, 1.0, cv2.NORM_MINMAX)

        def _resize(img: np.ndarray, scale: float) -> np.ndarray:
            if abs(scale - 1.0) < 1e-6:
                return img
            h, w = img.shape[:2]
            return cv2.resize(
                img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        ref_proc = _preprocess(ref_img)
        mov_proc = _preprocess(mov_img)
        ref_levels = {s: _resize(ref_proc, s) for s, _, _ in _GRID_PYRAMID}
        mov_levels = {s: _resize(mov_proc, s) for s, _, _ in _GRID_PYRAMID}

        rsx, rsy = float(ref_scale[0]), float(ref_scale[1])
        msx, msy = float(mov_scale[0]), float(mov_scale[1])

        n = len(src_pts)
        refined_src = src_pts.copy()
        scores      = np.zeros(n, dtype=np.float32)
        accepted    = np.zeros(n, dtype=bool)

        # Convert full-res coords to thumbnail coords for NCC
        src_thumb = src_pts / np.array([msx, msy])
        dst_thumb = dst_pts / np.array([rsx, rsy])

        for i in range(n):
            sp = src_thumb[i].copy()
            dp = dst_thumb[i]
            best_score = 0.0
            was_refined = False

            for scale, patch_size, search_radius in _GRID_PYRAMID:
                rl = ref_levels[scale]
                ml = mov_levels[scale]
                half = patch_size // 2

                # Template from reference
                rx, ry = int(round(dp[0] * scale)), int(round(dp[1] * scale))
                tx0, tx1 = rx - half, rx + half
                ty0, ty1 = ry - half, ry + half
                if tx0 < 0 or ty0 < 0 or tx1 > rl.shape[1] or ty1 > rl.shape[0]:
                    continue
                template = rl[ty0:ty1, tx0:tx1]
                if template.size == 0:
                    continue

                # Search window in moving
                sx_c = int(round(sp[0] * scale))
                sy_c = int(round(sp[1] * scale))
                wx0 = max(0, sx_c - search_radius - half)
                wy0 = max(0, sy_c - search_radius - half)
                wx1 = min(ml.shape[1], sx_c + search_radius + half)
                wy1 = min(ml.shape[0], sy_c + search_radius + half)
                window = ml[wy0:wy1, wx0:wx1]
                if window.shape[0] < template.shape[0] or window.shape[1] < template.shape[1]:
                    continue

                result = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                score = float(max_val) if np.isfinite(max_val) else 0.0
                best_score = max(best_score, score)

                if score >= float(ncc_min_score):
                    dx, dy = subpixel_peak_offset(result, max_loc)
                    peak_x = (wx0 + float(max_loc[0]) + dx + half) / scale
                    peak_y = (wy0 + float(max_loc[1]) + dy + half) / scale
                    sp = np.array([peak_x, peak_y])
                    was_refined = True
                    scores[i] = score

            if was_refined:
                refined_src[i] = [sp[0] * msx, sp[1] * msy]
                accepted[i] = True
            else:
                scores[i] = best_score

            if progress_cb is not None:
                progress_cb(i + 1, n)

        return refined_src, scores, accepted

    # ------------------------------------------------------------------
    # Step 5 – iterative LOO outlier rejection
    # ------------------------------------------------------------------

    @staticmethod
    def _iterative_loo_rejection(
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        scores: np.ndarray,
        *,
        regularization: float,
        outlier_factor: float,
        max_iterations: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Iteratively remove landmarks whose LOO TRE exceeds
        ``outlier_factor × median_LOO_TRE`` until stable or ``max_iterations``."""

        src = src_pts.copy()
        dst = dst_pts.copy()
        sc  = scores.copy()

        for iteration in range(max_iterations):
            n = len(src)
            if n < 4:
                log.warning(
                    "[GridNCC LOO] Only %d points left after %d iterations — stopping.",
                    n, iteration,
                )
                break

            # Compute LOO TRE for each point
            loo = np.zeros(n)
            for i in range(n):
                mask = np.arange(n) != i
                try:
                    wf = TPSWarpField(
                        src_pts=src[mask],
                        dst_pts=dst[mask],
                        regularization=regularization,
                    )
                    pred = wf.apply_to_points(src[i:i+1])[0]
                    loo[i] = np.linalg.norm(pred - dst[i])
                except Exception:
                    loo[i] = np.inf  # degenerate – always remove

            median_loo = float(np.median(loo))
            threshold  = outlier_factor * median_loo
            keep = loo <= threshold

            n_removed = int((~keep).sum())
            if n_removed == 0:
                log.info(
                    "[GridNCC LOO] Converged after %d iteration(s). "
                    "Final: %d landmarks, mean LOO=%.1f px",
                    iteration + 1, n, float(np.mean(loo)),
                )
                break

            log.info(
                "[GridNCC LOO] Iteration %d: removed %d outliers "
                "(threshold=%.1f px, median=%.1f px)",
                iteration + 1, n_removed, threshold, median_loo,
            )
            src = src[keep]
            dst = dst[keep]
            sc  = sc[keep]

        return src, dst, sc
