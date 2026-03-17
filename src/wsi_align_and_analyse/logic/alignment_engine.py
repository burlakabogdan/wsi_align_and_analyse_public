"""AlignmentEngine: compute rigid and affine transforms between WSIs.

This first iteration works on NumPy thumbnails (RGB) extracted by the
existing `WSIImporter`.  It purposefully avoids heavy CPU/GPU libraries
so that installation remains lightweight – OpenCV-Python is sufficient.

Public API (synchronous):
    compute_rigid(img_ref, img_mov) -> dx, dy
    compute_affine(img_ref, img_mov) -> (m00, m01, m02, m10, m11, m12)

Both functions accept *already-loaded* images (NumPy arrays, uint8) so
that the caller can decide resolution.  Typical usage in
`ProjectManager.align_wsi` will be:

    thumb_ref = importer_ref.get_thumbnail(max_size=2048)
    thumb_mov = importer_mov.get_thumbnail(max_size=2048)
    dx, dy = AlignmentEngine.compute_rigid(thumb_ref, thumb_mov)

The computed transforms are returned in image-pixel coordinates of the
**thumbnail**, therefore the caller must scale them to full-resolution
coordinates before saving.  For a first working demo we apply them
directly on the same thumbnail scale and persist – later we can refine.
"""

from __future__ import annotations

import cv2  # type: ignore
import warnings
import numpy as np
import os
from typing import Tuple, Optional

import logging
log = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Optional heavy dependency: SimpleITK (used only for mask-distance registration)
# -----------------------------------------------------------------------------

try:
    import SimpleITK as sitk  # type: ignore
except ModuleNotFoundError:  # keep library optional for lightweight installs
    sitk = None  # type: ignore
    log.warning("[AlignmentEngine] SimpleITK not available – mask-based rigid alignment disabled.")



class AlignmentEngine:
    """Static helpers for image registration."""

    # ----------------------------------------------------------
    # Rigid (translation-only) alignment via phase correlation
    # ----------------------------------------------------------
    @staticmethod
    def compute_rigid(img_ref: np.ndarray, img_mov: np.ndarray) -> Tuple[float, float]:
        """Return (dx, dy) that aligns *mov* onto *ref* using phase correlation."""
        warnings.warn(
            "AlignmentEngine.compute_rigid is deprecated and will be removed in a future "
            "release. Use the high-level alignment pipeline (aligment2) instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Ensure grayscale float32 images
        g_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY) if img_ref.ndim == 3 else img_ref
        g_mov = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY) if img_mov.ndim == 3 else img_mov
        g_ref32 = np.float32(g_ref)
        g_mov32 = np.float32(g_mov)

        # Ensure input images have identical dimensions for phase correlation
        if g_mov32.shape != g_ref32.shape:
            # Resize moving image to match reference size while keeping aspect ratio as close as possible
            h_ref, w_ref = g_ref32.shape
            g_mov32 = cv2.resize(g_mov32, (w_ref, h_ref), interpolation=cv2.INTER_AREA)
            print(
                f"[AlignmentEngine] Resized moving image from {g_mov.shape[::-1]} to {(w_ref, h_ref)} for phase correlation."
            )

        shift, _response = cv2.phaseCorrelate(g_ref32, g_mov32)
        dx, dy = shift  # OpenCV returns (x, y) floats
        print(f"rigid dx={dx:.1f}, dy={dy:.1f}")
        
        return dx, dy

    @staticmethod
    def align_by_centroid(mask_ref: np.ndarray, mask_mov: np.ndarray) -> np.ndarray:
        """Return 2x3 translation matrix that aligns centroids of two masks."""
        m_ref = cv2.moments(mask_ref)
        m_mov = cv2.moments(mask_mov)

        # Avoid division by zero if a mask is empty
        if m_ref["m00"] == 0 or m_mov["m00"] == 0:
            return np.eye(2, 3, dtype=np.float32)

        cx_ref = m_ref["m10"] / m_ref["m00"]
        cy_ref = m_ref["m01"] / m_ref["m00"]
        cx_mov = m_mov["m10"] / m_mov["m00"]
        cy_mov = m_mov["m01"] / m_mov["m00"]

        dx = cx_ref - cx_mov
        dy = cy_ref - cy_mov

        M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        return M

    @staticmethod
    def align_intensity_ecc(
        ref_gray: np.ndarray,
        mov_gray: np.ndarray,
        mask: np.ndarray,
        initial_warp_matrix: np.ndarray | None = None,
    ) -> np.ndarray:
        """Refine alignment using intensity-based ECC algorithm.

        Args:
            ref_gray: Reference grayscale image.
            mov_gray: Moving grayscale image.
            mask: Mask to define the area for alignment.
            initial_warp_matrix: Initial guess for the transformation matrix.

        Returns:
            The refined 2x3 affine transformation matrix.
        """
        number_of_iterations = 100
        termination_eps = 1e-6
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            number_of_iterations,
            termination_eps,
        )

        # Use MOTION_EUCLIDEAN to prevent unwanted scaling. We only want to refine rotation and translation.
        warp_mode = cv2.MOTION_EUCLIDEAN

        # Initialize warp matrix
        if initial_warp_matrix is None:
            warp_matrix = np.eye(2, 3, dtype=np.float32)
        else:
            warp_matrix = initial_warp_matrix.astype(np.float32)

        try:
            _, M = cv2.findTransformECC(
                ref_gray,
                mov_gray,
                warp_matrix,
                warp_mode,
                criteria,
                mask,  # Use mask to focus on relevant areas
                5,  # Gaussian blur size
            )
            return M if M is not None else warp_matrix
        except cv2.error as e:
            print(f"[AlignmentEngine] ECC alignment failed: {e}")
            return warp_matrix  # Return initial guess on failure

    # ----------------------------------------------------------------------
    # Rigid alignment via SimpleITK on tissue masks (signed distance maps)
    # ----------------------------------------------------------------------
    @staticmethod
    def compute_rigid_mask_sitk(
        mask_ref: np.ndarray,
        mask_mov: np.ndarray,
        *,
        init_dx: float | None = None,
        init_dy: float | None = None,
        init_angle_deg: float | None = None,
        metric: str = "correlation",
        max_iter: int = 100,
    ) -> Tuple[float, float, float]:
        """Rigidly align *mask_mov* onto *mask_ref* using SimpleITK.

        Parameters
        ----------
        mask_ref, mask_mov
            Binary uint8 / bool masks (same size). Non-zero → tissue.
        init_dx, init_dy, init_angle_deg
            Optional initial guess from fast phase correlation (thumbnail px).
        metric
            'correlation' (default) or 'mattes' for Mutual Information.
        max_iter
            Maximum optimizer iterations.

        Returns
        -------
        angle_deg, dx, dy : float
            Rotation (CCW, degrees) and translation that map MOV → REF
            in **mask pixel coordinates**. Scale to full-res as needed.
        """

        if sitk is None:
            raise RuntimeError("SimpleITK not installed – cannot run compute_rigid_mask_sitk.")

        if mask_ref.shape != mask_mov.shape:
            raise ValueError("Masks must be the same shape for rigid registration.")

        # Convert numpy → sitk (SimpleITK expects images with origin (0,0) and spacing 1)
        def _to_dmap(binary: np.ndarray) -> sitk.Image:
            """Binary mask → signed Maurer distance map (float32)."""
            img = sitk.GetImageFromArray(binary.astype(np.uint8))
            # Inside tissue: positive distance; outside: negative
            dmap = sitk.SignedMaurerDistanceMap(img, insideIsPositive=True, squaredDistance=False)
            return dmap

        # Pre-align masks by moving centroid of MOV to REF to ensure overlap.
        def _centroid(binary: np.ndarray) -> tuple[float, float]:
            ys, xs = np.nonzero(binary)
            return float(xs.mean()), float(ys.mean()) if xs.size else (binary.shape[1] / 2, binary.shape[0] / 2)

        cx_ref, cy_ref = _centroid(mask_ref)
        cx_mov, cy_mov = _centroid(mask_mov)

        # Initial translation bringing centroids together unless user supplied guess
        if init_dx is None or init_dy is None:
            init_dx = cx_ref - cx_mov
            init_dy = cy_ref - cy_mov

        d_ref = _to_dmap(mask_ref)
        d_mov = _to_dmap(mask_mov)

        # ---- Build registration method -----------------------------------
        R = sitk.ImageRegistrationMethod()

        if metric == "correlation":
            R.SetMetricAsCorrelation()
        else:  # 'mattes'
            R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)

        R.SetMetricSamplingPercentage(1.0)
        R.SetMetricSamplingStrategy(R.NONE)

        # Optimizer: regular-step gradient descent is robust for small parameter count.
        R.SetOptimizerAsRegularStepGradientDescent(
            learningRate=2.0,
            minStep=0.01,
            numberOfIterations=max_iter,
            gradientMagnitudeTolerance=1e-4,
        )

        # Transformation model: 2D Euler (rotation + translation, isotropic)
        tx = sitk.Euler2DTransform()

        if init_angle_deg is not None:
            tx.SetAngle(np.deg2rad(init_angle_deg))
        if init_dx is not None and init_dy is not None:
            tx.SetTranslation((init_dx, init_dy))

        R.SetInitialTransform(tx, inPlace=False)

        # Execute registration (returns the final transform)
        try:
            R.Execute(d_ref, d_mov)
        except Exception as e:
            print(f"[AlignmentEngine] SimpleITK optimizer failed ({e}); falling back to centroid shift only.")
            return 0.0, float(init_dx), float(init_dy)

        # tx was updated in place
        try:
            angle = np.rad2deg(tx.GetAngle())
            dx, dy = tx.GetTranslation()
        except AttributeError:  # in case tx became CompositeTransform
            if isinstance(tx, sitk.CompositeTransform) and tx.GetNumberOfTransforms() > 0:
                sub_tx = tx.GetNthTransform(0)
                angle = np.rad2deg(sub_tx.GetAngle()) if hasattr(sub_tx, "GetAngle") else 0.0
                dx, dy = sub_tx.GetTranslation() if hasattr(sub_tx, "GetTranslation") else (init_dx, init_dy)
            else:
                angle, dx, dy = 0.0, init_dx, init_dy

        return float(angle), float(dx), float(dy)

    # ----------------------------------------------------------------------
    # Rigid alignment via contour matching (RANSAC on exterior outlines)
    # ----------------------------------------------------------------------
    @staticmethod
    def compute_rigid_contour(
        mask_ref: np.ndarray,
        mask_mov: np.ndarray,
        *,
        sample: int = 1500,
        ransac_thresh: float = 5.0,
        force_centroid: bool = False,
    ) -> Tuple[float, float, float]:
        """Estimate rotation (deg) and translation aligning MOV to REF via contours.

        Steps:
            1. Extract external contours of binary masks.
            2. Uniformly resample `sample` points from each contour set.
            3. Use cv2.estimateAffinePartial2D (RANSAC) to fit 2×3 matrix
               (rotation+translation, no scaling).
        Returns angle_deg, dx, dy in mask pixel coordinates.
        """

        # --- Fallback function for pure translation by centroids ---
        def _centroid_shift():
            cy_ref, cx_ref = np.array(np.nonzero(mask_ref)).mean(axis=1)
            cy_mov, cx_mov = np.array(np.nonzero(mask_mov)).mean(axis=1)
            return 0.0, float(cx_ref - cx_mov), float(cy_ref - cy_mov)

        if force_centroid:
            return _centroid_shift()

        # Extract contour points
        def _contour_points(mask: np.ndarray) -> np.ndarray:
            """Return points of the largest contour (tissue) only."""
            # Use RETR_EXTERNAL to get only the outermost contours
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                return np.empty((0, 2), np.float32)
            largest = max(cnts, key=cv2.contourArea)
            return largest.squeeze(1).astype(np.float32)

        pts_ref = _contour_points(mask_ref)
        pts_mov = _contour_points(mask_mov)

        if pts_ref.shape[0] < 4 or pts_mov.shape[0] < 4:
            # Fallback to centroid shift
            return _centroid_shift()

        # Randomly sample to fixed size for speed/robustness
        rng = np.random.default_rng(0)
        if pts_ref.shape[0] > sample:
            pts_ref = pts_ref[rng.choice(pts_ref.shape[0], sample, replace=False)]
        if pts_mov.shape[0] > sample:
            pts_mov = pts_mov[rng.choice(pts_mov.shape[0], sample, replace=False)]

        # estimate 2×3 affine with no scaling (set 'fullAffine=False')
        M, inliers = cv2.estimateAffinePartial2D(
            pts_mov,
            pts_ref,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=5000,
            confidence=0.995,
            refineIters=10,
        )

        if M is None:
            # fallback: centroid shift
            return _centroid_shift()

        m00, m01, m02, m10, m11, m12 = M.flatten()

        # ----------------------------------------------
        # Fix possible reflection (negative determinant)
        # ----------------------------------------------
        det = m00 * m11 - m01 * m10
        if det < 0:
            # Flip first column to remove reflection
            M[:, 0] *= -1
            # Re-extract after modification
            m00, m01, m02, m10, m11, m12 = M.flatten()

        angle_rad = np.arctan2(m10, m00)
        dx, dy = m02, m12
        angle_deg = float(np.rad2deg(angle_rad))
        # Reject improbable 180° solutions
        if abs(angle_deg) > 90:
            # fallback to pure translation by centroids
            return _centroid_shift()

        return angle_deg, float(dx), float(dy)

    # ------------------------------------------------------------------
    # Subpixel translation refinement (phase correlation)
    # ------------------------------------------------------------------
    @staticmethod
    def refine_translation_phase(
        img_ref: np.ndarray, img_mov: np.ndarray
    ) -> Tuple[float, float]:
        """Return subpixel (dx, dy) that aligns mov to ref using phase correlation.

        Images must be single-channel (binary or grayscale) and same size.
        """
        if img_ref.dtype != np.float32:
            img_ref_f = img_ref.astype(np.float32)
        else:
            img_ref_f = img_ref
        if img_mov.dtype != np.float32:
            img_mov_f = img_mov.astype(np.float32)
        else:
            img_mov_f = img_mov
        shift, _ = cv2.phaseCorrelate(img_ref_f, img_mov_f)
        dx, dy = shift  # note: cv2 returns (dx, dy)
        return float(dx), float(dy)

    # ----------------------------------------------------------
    # Full affine alignment via feature matching & RANSAC
    # ----------------------------------------------------------
    @staticmethod
    def compute_affine(
        img_ref: np.ndarray,
        img_mov: np.ndarray,
        *,
        max_features: int = 10000,
        ransac_thresh: float = 2.0,
        mask_mode: str = "tissue",  # 'tissue' | 'edges' | 'edgeband' | 'none'
    ) -> Tuple[float, float, float, float, float, float]:
        """Estimate 2×3 affine matrix that maps *mov* → *ref*.

        Returns (m00, m01, m02, m10, m11, m12).  If estimation fails, an
        identity matrix is returned.
        """
        warnings.warn(
            "AlignmentEngine.compute_affine is deprecated and will be removed in a future "
            "release. Use the new AlignmentPipeline instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        # ORB offers license-friendly alternative to SIFT/SURF; work in grayscale to increase reliability
        g_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY) if img_ref.ndim == 3 else img_ref
        g_mov = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY) if img_mov.ndim == 3 else img_mov

        # --------------------------------------------------
        # 1) Contrast-limited adaptive histogram equalization
        # --------------------------------------------------
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        g_ref = clahe.apply(g_ref)
        g_mov = clahe.apply(g_mov)

        # --------------------------------------------------
        # 2) Quick tissue masks via Otsu threshold (invert so tissue==255)
        # --------------------------------------------------
        _, mask_ref = cv2.threshold(g_ref, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, mask_mov = cv2.threshold(g_mov, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Remove tiny noise
        kernel = np.ones((3, 3), np.uint8)
        mask_ref = cv2.morphologyEx(mask_ref, cv2.MORPH_OPEN, kernel)
        mask_mov = cv2.morphologyEx(mask_mov, cv2.MORPH_OPEN, kernel)

        # Optionally restrict keypoints to the tissue–background boundary
        if mask_mode == "edges":
            edge_ref = cv2.Canny(mask_ref, 50, 150)
            edge_mov = cv2.Canny(mask_mov, 50, 150)
            kp_mask_ref, kp_mask_mov = edge_ref, edge_mov
        elif mask_mode == "edgeband":
            band = cv2.Canny(mask_ref, 50, 150)
            band = cv2.dilate(band, np.ones((9, 9), np.uint8))   # розширюємо  ~40-50 px
            kp_mask_ref, kp_mask_mov = band, cv2.dilate(band, np.ones((9,9),np.uint8))    
        elif mask_mode == "none":
            kp_mask_ref = kp_mask_mov = None
        else:  # 'tissue' (default)
            kp_mask_ref, kp_mask_mov = mask_ref, mask_mov

        # Detect ORB keypoints and descriptors with tuned parameters for better quality
        orb = cv2.ORB_create(
            nfeatures=max_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,  # lower threshold captures more edge points
            fastThreshold=5,   # more sensitive FAST detector
        )

        kp_ref, des_ref = orb.detectAndCompute(g_ref, kp_mask_ref)
        kp_mov, des_mov = orb.detectAndCompute(g_mov, kp_mask_mov)

        # Optional uniform grid thinning to force spatial coverage (incl. edges)
        def _retain_grid(kps, des, img_shape, cells=(20, 20), keep_per_cell=2):
            """Keep at most *keep_per_cell* strongest keypoints per grid cell.

            Returns filtered kps, des (in same order).
            """
            h, w = img_shape
            cell_w, cell_h = w / cells[0], h / cells[1]
            buckets: list[list[tuple[float, int]]] = [list() for _ in range(cells[0] * cells[1])]
            for idx, kp in enumerate(kps):
                cx = int(kp.pt[0] // cell_w)
                cy = int(kp.pt[1] // cell_h)
                if 0 <= cx < cells[0] and 0 <= cy < cells[1]:
                    buckets[cy * cells[0] + cx].append((kp.response, idx))

            keep_indices: list[int] = []
            for bucket in buckets:
                bucket.sort(reverse=True)
                keep_indices.extend([idx for _resp, idx in bucket[:keep_per_cell]])

            if not keep_indices:
                return kps, des  # nothing to filter
            kps_filt = [kps[i] for i in keep_indices]
            des_filt = des[keep_indices, :] if des is not None else None
            return kps_filt, des_filt

        GRID_CELLS = (20, 20)
        KEEP_PER_CELL = 3
        kp_ref, des_ref = _retain_grid(kp_ref, des_ref, g_ref.shape, GRID_CELLS, KEEP_PER_CELL)
        kp_mov, des_mov = _retain_grid(kp_mov, des_mov, g_mov.shape, GRID_CELLS, KEEP_PER_CELL)

        if des_ref is None or des_mov is None:
            return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0

        # Hamming distance matcher for ORB (KNN + Lowe-ratio)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn_matches = bf.knnMatch(des_ref, des_mov, k=2)

        good: list[cv2.DMatch] = []
        for m, n in knn_matches:
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < 4:
            return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0

        # Convert to point arrays
        matches = sorted(good, key=lambda m: m.distance)

        pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in matches])
        pts_mov = np.float32([kp_mov[m.trainIdx].pt for m in matches])

        # OpenCV < 4.5 accepted `ransacThreshold`, >=4.5 renamed to `ransacReprojThreshold`.
        try:
            M, inliers = cv2.estimateAffine2D(
                pts_mov,
                pts_ref,
                ransacReprojThreshold=ransac_thresh,
                maxIters=5000,
                confidence=0.995,
                refineIters=10,
            )
        except TypeError:  # fallback for older param name
            M, inliers = cv2.estimateAffine2D(
                pts_mov,
                pts_ref,
                ransacThreshold=ransac_thresh,
                maxIters=5000,
                confidence=0.995,
                refineIters=10,
            )
        if M is None:
            print("compute_affine: estimation failed; returning identity")
            return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0

        m00, m01, m02, m10, m11, m12 = M.flatten()

        # --------------------------------------------------
        # Debug: save visualisation of first 40 matches with inlier mask
        # --------------------------------------------------
        DEBUG_MATCHES = True  # set True for one-off inspection
        if DEBUG_MATCHES:
            try:
                slice_n = min(40, len(matches))
                matches_subset = matches[:slice_n]
                mask_subset = (
                    inliers.ravel().tolist()[:slice_n] if inliers is not None else None
                )
                draw_params = dict(
                    matchesMask=mask_subset,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                )
                vis = cv2.drawMatches(
                    img_ref,
                    kp_ref,
                    img_mov,
                    kp_mov,
                    matches_subset,
                    None,
                    **draw_params,
                )
                out_path = os.path.join(os.getcwd(), "affine_matches.png")
                cv2.imwrite(out_path, vis)
                print(f"[AlignmentEngine] Debug matches saved to {out_path}")
            except Exception as e:
                print(f"[AlignmentEngine] Failed to save debug matches: {e}")

        return float(m00), float(m01), float(m02), float(m10), float(m11), float(m12)

    @staticmethod
    def apply_rigid_transform(
        img: np.ndarray,
        angle_deg: float,
        dx: float,
        dy: float,
        border_mode: int = cv2.BORDER_CONSTANT,
        border_value: Tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> np.ndarray:
        """Apply rotation and translation to an image.

        Parameters
        ----------
        img
            Input image (any number of channels).
        angle_deg
            Rotation angle in degrees (counter-clockwise).
        dx, dy
            Translation in pixels.
        border_mode
            cv2 border mode (e.g., cv2.BORDER_CONSTANT).
        border_value
            Value for constant border (4-tuple for RGBA).

        Returns
        -------
        Transformed image, same size as input.
        """
        h, w = img.shape[:2]
        center = (w / 2, h / 2)

        # Get rotation matrix
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        # Add translation
        rot_mat[0, 2] += dx
        rot_mat[1, 2] += dy

        # Apply the transformation
        return cv2.warpAffine(
            img,
            rot_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=border_mode,
            borderValue=border_value,
        )
