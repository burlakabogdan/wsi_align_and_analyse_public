"""Unified WarpField hierarchy for WSI geometric registration.

Public API
----------
WarpField          -- Abstract base class; all transforms implement this interface.
AffineWarpField    -- Wraps a 2×3 affine matrix (identity by default).
TPSWarpField       -- Thin Plate Splines non-linear deformation.
CompositeWarpField -- Ordered composition of multiple WarpField objects.

Design notes
------------
* ``source_resolution`` (µm/px) is the resolution at which the transform was
  computed.  ``apply_to_points`` accepts an optional ``target_res`` and will
  scale the *input* coordinates before applying the transform and scale the
  *output* back — so callers that work at a different zoom level don't need to
  handle scaling themselves.
* No PyQt6 / GUI imports are allowed in this module (pure logic layer).
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
Points = np.ndarray  # shape (N, 2) float64, columns [x, y]

__all__ = [
    "WarpField",
    "AffineWarpField",
    "TPSWarpField",
    "CompositeWarpField",
]


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class WarpField(ABC):
    """Abstract interface for all geometric transformations.

    Subclasses must implement ``apply_to_points``.  The default
    ``apply_to_polygons`` delegates to ``apply_to_points`` ring-by-ring.

    Parameters
    ----------
    source_resolution : float
        Spatial resolution (µm/pixel) at which this transform was computed.
        Use 0.0 if the resolution is unknown / irrelevant.
    """

    def __init__(self, source_resolution: float = 0.0) -> None:
        self.source_resolution: float = float(source_resolution)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    @abstractmethod
    def apply_to_points(
        self,
        points: Points,
        target_res: Optional[float] = None,
    ) -> Points:
        """Transform an array of (x, y) points.

        Parameters
        ----------
        points : np.ndarray, shape (N, 2)
            Input coordinates in the *source* coordinate space.
        target_res : float | None
            If provided and ``self.source_resolution > 0``, the input points
            are assumed to be in *target_res* µm/px space and are scaled to
            the transform's ``source_resolution`` before applying, then
            scaled back.  Pass ``None`` to skip scaling.

        Returns
        -------
        np.ndarray, shape (N, 2)
            Transformed coordinates.
        """

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    def apply_to_polygons(
        self,
        polygons: List[List[Tuple[float, float]]],
        target_res: Optional[float] = None,
    ) -> List[List[Tuple[float, float]]]:
        """Transform a list of polygon rings.

        Parameters
        ----------
        polygons : list of rings
            Each ring is a list of (x, y) tuples.
        target_res : float | None
            Forwarded to ``apply_to_points``.

        Returns
        -------
        list of rings with transformed coordinates.
        """
        result: List[List[Tuple[float, float]]] = []
        for ring in polygons:
            if not ring:
                result.append([])
                continue
            pts = np.asarray(ring, dtype=np.float64)
            transformed = self.apply_to_points(pts, target_res=target_res)
            result.append([(float(x), float(y)) for x, y in transformed])
        return result

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _scale_to_source(
        self, points: Points, target_res: Optional[float]
    ) -> Tuple[Points, float]:
        """Return points scaled to source_resolution and the inverse factor.

        If ``target_res`` is None or ``source_resolution`` is 0, returns
        points unchanged and factor=1.0.
        """
        if target_res is None or self.source_resolution <= 0.0 or target_res <= 0.0:
            return points, 1.0
        factor = target_res / self.source_resolution  # scale factor to apply to coords
        return points * factor, 1.0 / factor

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} source_res={self.source_resolution}µm/px>"


# ---------------------------------------------------------------------------
# Affine (wraps 2×3 matrix)
# ---------------------------------------------------------------------------

class AffineWarpField(WarpField):
    """Affine transform backed by a 2×3 OpenCV-style matrix.

    The matrix maps *source* → *destination*:

        [x']   [m00  m01  m02] [x]
        [y'] = [m10  m11  m12] [y]
                               [1]

    Parameters
    ----------
    matrix : array-like, shape (2, 3) or (6,)
        Affine matrix.  Defaults to identity if not provided.
    source_resolution : float
        Resolution (µm/px) at which the transform was computed.
    """

    def __init__(
        self,
        matrix: Optional[np.ndarray] = None,
        source_resolution: float = 0.0,
    ) -> None:
        super().__init__(source_resolution)
        if matrix is None:
            self._matrix: np.ndarray = np.eye(2, 3, dtype=np.float64)
        else:
            m = np.asarray(matrix, dtype=np.float64)
            if m.shape == (6,):
                m = m.reshape(2, 3)
            if m.shape != (2, 3):
                raise ValueError(
                    f"Affine matrix must be shape (2,3) or (6,), got {m.shape}"
                )
            self._matrix = m.copy()

    # ------------------------------------------------------------------

    @property
    def matrix(self) -> np.ndarray:
        """Return a copy of the 2×3 affine matrix."""
        return self._matrix.copy()

    def to_matrix(self) -> np.ndarray:
        """Return the 2×3 affine matrix (for DB persistence)."""
        return self._matrix.copy()

    def to_flat(self) -> Tuple[float, float, float, float, float, float]:
        """Return (m00, m01, m02, m10, m11, m12) for DB storage."""
        m = self._matrix
        return (
            float(m[0, 0]), float(m[0, 1]), float(m[0, 2]),
            float(m[1, 0]), float(m[1, 1]), float(m[1, 2]),
        )

    @classmethod
    def from_flat(
        cls,
        m00: float, m01: float, m02: float,
        m10: float, m11: float, m12: float,
        source_resolution: float = 0.0,
    ) -> "AffineWarpField":
        """Construct from the six DB float columns."""
        matrix = np.array([[m00, m01, m02], [m10, m11, m12]], dtype=np.float64)
        return cls(matrix=matrix, source_resolution=source_resolution)

    # ------------------------------------------------------------------

    def apply_to_points(
        self,
        points: Points,
        target_res: Optional[float] = None,
    ) -> Points:
        """Apply the affine transform to (N, 2) points array."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, 2)

        scaled_pts, inv_factor = self._scale_to_source(pts, target_res)

        # Homogeneous coordinates: (N, 3)
        ones = np.ones((scaled_pts.shape[0], 1), dtype=np.float64)
        homogeneous = np.hstack([scaled_pts, ones])  # (N, 3)

        # (N, 2) = (N, 3) @ (3, 2)
        transformed = homogeneous @ self._matrix.T  # (N, 2)

        return transformed * inv_factor

    def __repr__(self) -> str:  # pragma: no cover
        m = self._matrix
        return (
            f"<AffineWarpField [[{m[0,0]:.4f} {m[0,1]:.4f} {m[0,2]:.4f}] "
            f"[{m[1,0]:.4f} {m[1,1]:.4f} {m[1,2]:.4f}]] "
            f"res={self.source_resolution}µm/px>"
        )


# ---------------------------------------------------------------------------
# TPS (Thin Plate Splines)
# ---------------------------------------------------------------------------

class TPSWarpField(WarpField):
    """Non-linear Thin Plate Spline deformation.

    Fitted from a set of corresponding control point pairs
    (``src_pts``, ``dst_pts``).

    The TPS kernel is:  U(r) = r² · log(r²)  (2-D).

    After ``fit()``, ``apply_to_points`` evaluates the interpolated
    displacement at arbitrary locations.

    Parameters
    ----------
    src_pts : array-like, shape (K, 2)
        Control points in the *source* (moving) coordinate space.
    dst_pts : array-like, shape (K, 2)
        Corresponding control points in the *destination* (reference) space.
    source_resolution : float
        Resolution (µm/px) at which the control points were placed.
    regularization : float
        Regularization (bending energy) weight λ.  0 = exact interpolation.
    """

    def __init__(
        self,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        source_resolution: float = 0.0,
        regularization: float = 0.0,
    ) -> None:
        super().__init__(source_resolution)

        src = np.asarray(src_pts, dtype=np.float64)
        dst = np.asarray(dst_pts, dtype=np.float64)

        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
            raise ValueError(
                f"src_pts and dst_pts must both be (K, 2), "
                f"got {src.shape} and {dst.shape}"
            )
        if src.shape[0] < 3:
            raise ValueError("TPS requires at least 3 control point pairs.")

        self._validate_control_points(src, dst)

        self._src_pts = src
        self._dst_pts = dst
        self._regularization = float(regularization)
        self._src_center, self._src_scale = self._normalization_params(src)
        self._dst_center, self._dst_scale = self._normalization_params(dst)
        self._src_pts_norm = (self._src_pts - self._src_center) / self._src_scale
        self._dst_pts_norm = (self._dst_pts - self._dst_center) / self._dst_scale
        self._coeffs_x: Optional[np.ndarray] = None
        self._coeffs_y: Optional[np.ndarray] = None
        self._fit()

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    @staticmethod
    def _tps_kernel(r2: np.ndarray) -> np.ndarray:
        """Evaluate U(r) = r² · log(r²) with U(0) = 0."""
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(r2 == 0.0, 0.0, r2 * np.log(r2))
        return val

    def _build_K(self, pts: np.ndarray) -> np.ndarray:
        """Build K matrix (K_ij = U(|p_i - p_j|²)) for a set of points."""
        n = pts.shape[0]
        diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]  # (n, n, 2)
        r2 = np.sum(diff ** 2, axis=2)  # (n, n)
        return self._tps_kernel(r2)

    @staticmethod
    def _normalization_params(pts: np.ndarray) -> Tuple[np.ndarray, float]:
        center = np.mean(pts, axis=0)
        centered = pts - center
        rms_radius = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
        if not np.isfinite(rms_radius) or rms_radius <= 0.0:
            raise ValueError("TPS control points must span a non-zero area.")
        return center, rms_radius

    @staticmethod
    def _validate_control_points(
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        *,
        min_distance_px: float = 2.0,
    ) -> None:
        def _ensure_well_conditioned(name: str, pts: np.ndarray) -> None:
            centered = pts - np.mean(pts, axis=0)
            rank = np.linalg.matrix_rank(centered)
            if rank < 2:
                raise ValueError(
                    f"{name} landmarks are colinear or degenerate. "
                    "Place points spanning a 2D area."
                )

            diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff ** 2, axis=2))
            tri = np.triu(np.ones(dist.shape, dtype=bool), k=1)
            if np.any(dist[tri] < float(min_distance_px)):
                raise ValueError(
                    f"{name} landmarks contain duplicate or near-duplicate points "
                    f"closer than {min_distance_px:.1f} px."
                )

        _ensure_well_conditioned("Moving", src_pts)
        _ensure_well_conditioned("Reference", dst_pts)

    def _fit(self) -> None:
        """Solve the TPS linear system to obtain interpolation coefficients."""
        n = self._src_pts_norm.shape[0]
        K = self._build_K(self._src_pts_norm)

        if self._regularization > 0.0:
            K += self._regularization * np.eye(n)

        # Build P matrix: [1  x  y]
        P = np.hstack([np.ones((n, 1)), self._src_pts_norm])  # (n, 3)

        # Build full system matrix L:
        # [ K    P  ]
        # [ P^T  0  ]
        L = np.zeros((n + 3, n + 3), dtype=np.float64)
        L[:n, :n] = K
        L[:n, n:] = P
        L[n:, :n] = P.T

        # Right-hand side: target coordinates
        rhs_x = np.concatenate([self._dst_pts_norm[:, 0], np.zeros(3)])
        rhs_y = np.concatenate([self._dst_pts_norm[:, 1], np.zeros(3)])

        try:
            self._coeffs_x = np.linalg.solve(L, rhs_x)
            self._coeffs_y = np.linalg.solve(L, rhs_y)
        except np.linalg.LinAlgError as exc:
            log.error("TPS fitting failed (singular matrix): %s", exc)
            raise ValueError(
                "TPS fitting failed because the landmark configuration is numerically unstable."
            ) from exc

    # ------------------------------------------------------------------

    def apply_to_points(
        self,
        points: Points,
        target_res: Optional[float] = None,
    ) -> Points:
        """Evaluate the TPS at the given (N, 2) query points."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, 2)

        scaled_pts, inv_factor = self._scale_to_source(pts, target_res)

        pts_norm = (scaled_pts - self._src_center) / self._src_scale
        n_ctrl = self._src_pts_norm.shape[0]
        n_query = scaled_pts.shape[0]

        # Pairwise squared distances between query points and control points
        diff = pts_norm[:, np.newaxis, :] - self._src_pts_norm[np.newaxis, :, :]  # (N, K, 2)
        r2 = np.sum(diff ** 2, axis=2)  # (N, K)
        U = self._tps_kernel(r2)  # (N, K)

        # Affine part: [1  x  y]
        P = np.hstack([np.ones((n_query, 1)), pts_norm])  # (N, 3)

        # Full feature vector per query point
        phi = np.hstack([U, P])  # (N, K+3)

        x_out = phi @ self._coeffs_x  # (N,)
        y_out = phi @ self._coeffs_y  # (N,)

        result_norm = np.stack([x_out, y_out], axis=1)  # (N, 2)
        result = result_norm * self._dst_scale + self._dst_center
        return result * inv_factor

    # ------------------------------------------------------------------

    def compute_dense_dvf_region(
        self,
        origin_x: int,
        origin_y: int,
        width: int,
        height: int,
        step_px: int = 1,
    ) -> np.ndarray:
        """Compute a dense displacement field over an arbitrary ROI."""
        step = max(int(step_px), 1)
        ys = np.arange(origin_y, origin_y + height, step, dtype=np.float64)
        xs = np.arange(origin_x, origin_x + width, step, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(xs, ys)
        query = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
        transformed = self.apply_to_points(query)
        disp = transformed - query
        return disp.reshape(len(ys), len(xs), 2).astype(np.float32)

    def compute_dense_dvf(
        self,
        shape: Tuple[int, int],
        downsample: int = 1,
    ) -> np.ndarray:
        """Compute a dense Displacement Vector Field (DVF) for Jacobian analysis.

        Parameters
        ----------
        shape : (height, width)
            Spatial extent of the field (in source coordinate units).
        downsample : int
            Compute DVF at every *downsample* pixels to save memory.

        Returns
        -------
        np.ndarray, shape (H//downsample, W//downsample, 2)
            Channel 0 = u_x (horizontal displacement),
            Channel 1 = u_y (vertical displacement).
        """
        h, w = shape
        return self.compute_dense_dvf_region(0, 0, w, h, step_px=downsample)

    @property
    def src_pts(self) -> np.ndarray:
        return self._src_pts.copy()

    @property
    def dst_pts(self) -> np.ndarray:
        return self._dst_pts.copy()

    @property
    def n_landmarks(self) -> int:
        return int(self._src_pts.shape[0])

    @property
    def regularization(self) -> float:
        return float(self._regularization)

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict (for DB persistence)."""
        return {
            "src_pts": self._src_pts.tolist(),
            "dst_pts": self._dst_pts.tolist(),
            "regularization": self._regularization,
            "source_resolution": self.source_resolution,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TPSWarpField":
        """Reconstruct from a dict produced by :meth:`to_dict`."""
        return cls(
            src_pts=np.asarray(data["src_pts"], dtype=np.float64),
            dst_pts=np.asarray(data["dst_pts"], dtype=np.float64),
            regularization=float(data.get("regularization", 0.0)),
            source_resolution=float(data.get("source_resolution", 0.0)),
        )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<TPSWarpField n_landmarks={self.n_landmarks} "
            f"reg={self._regularization} res={self.source_resolution}µm/px>"
        )


# ---------------------------------------------------------------------------
# Composite
# ---------------------------------------------------------------------------

class CompositeWarpField(WarpField):
    """Ordered composition of multiple WarpField objects.

    Transforms are applied sequentially:
        P' = T_n(... T_2(T_1(P)) ...)

    Example
    -------
    >>> comp = CompositeWarpField([phase_shift, affine, tps])
    >>> aligned = comp.apply_to_points(cell_coords)

    Parameters
    ----------
    fields : sequence of WarpField
        Ordered list of transforms to compose.
    source_resolution : float
        Resolution context for the composite as a whole.
        Defaults to the first field's source_resolution if not specified.
    """

    def __init__(
        self,
        fields: Sequence[WarpField],
        source_resolution: float = 0.0,
    ) -> None:
        if not fields:
            raise ValueError("CompositeWarpField requires at least one field.")
        res = source_resolution or fields[0].source_resolution
        super().__init__(res)
        self._fields: List[WarpField] = list(fields)

    @property
    def fields(self) -> List[WarpField]:
        return list(self._fields)

    def apply_to_points(
        self,
        points: Points,
        target_res: Optional[float] = None,
    ) -> Points:
        """Apply each transform in order."""
        pts = np.asarray(points, dtype=np.float64)
        for field in self._fields:
            pts = field.apply_to_points(pts, target_res=target_res)
            # After the first transform, we are in transformed space;
            # subsequent transforms operate in their own space (no further scaling).
            target_res = None
        return pts

    def __repr__(self) -> str:  # pragma: no cover
        names = ", ".join(type(f).__name__ for f in self._fields)
        return f"<CompositeWarpField [{names}] res={self.source_resolution}µm/px>"


# ---------------------------------------------------------------------------
# Cross-Validation λ selection utilities
# ---------------------------------------------------------------------------


def compute_loo_tre_for_lambdas(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    lambdas: Sequence[float],
    *,
    progress_cb=None,
) -> dict:
    """Compute Leave-One-Out TRE for each candidate regularization λ.

    For every λ in *lambdas*, a LOO TRE is computed by fitting a
    :class:`TPSWarpField` on *N − 1* landmarks, predicting the excluded
    landmark, and measuring the Euclidean error.  The raw per-point distances
    are aggregated into summary statistics.

    Parameters
    ----------
    src_pts : (K, 2) array-like
        Control points in the moving/source coordinate space.
    dst_pts : (K, 2) array-like
        Corresponding control points in the reference/destination space.
    lambdas : sequence of float
        Candidate regularization values to evaluate (e.g. ``[0.001, 0.01,
        0.1, 1, 10, 100]``).
    progress_cb : callable(done: int, total: int) | None
        Optional progress callback.  Called once after each λ completes with
        the number of λ values finished so far and the total count.

    Returns
    -------
    dict mapping float → dict with keys:
        ``"mean"``      – mean LOO TRE across all landmarks (px)
        ``"median"``    – median LOO TRE (px)
        ``"p90"``       – 90th-percentile LOO TRE (px)
        ``"max"``       – maximum LOO TRE (px)
        ``"per_point"`` – list[float] of per-landmark LOO TRE values
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    n = src.shape[0]
    total = len(lambdas)
    results: dict = {}

    for done, lam in enumerate(lambdas, start=1):
        per_point: List[float] = []
        for i in range(n):
            keep = [j for j in range(n) if j != i]
            try:
                wf_loo = TPSWarpField(
                    src_pts=src[keep],
                    dst_pts=dst[keep],
                    regularization=float(lam),
                )
                predicted = wf_loo.apply_to_points(src[[i]])
                err = float(np.linalg.norm(predicted[0] - dst[i]))
            except Exception:
                err = float("nan")
            per_point.append(err)

        arr = np.asarray(per_point, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            results[float(lam)] = {
                "mean": float("nan"),
                "median": float("nan"),
                "p90": float("nan"),
                "max": float("nan"),
                "per_point": per_point,
            }
        else:
            results[float(lam)] = {
                "mean": float(np.mean(finite)),
                "median": float(np.median(finite)),
                "p90": float(np.percentile(finite, 90)),
                "max": float(np.max(finite)),
                "per_point": per_point,
            }

        if progress_cb is not None:
            progress_cb(done, total)

    return results


def optimal_lambda(loo_results: dict) -> float:
    """Return the λ key with the minimum mean LOO TRE.

    Parameters
    ----------
    loo_results : dict
        Output of :func:`compute_loo_tre_for_lambdas`.

    Returns
    -------
    float
        The λ candidate with the lowest ``"mean"`` LOO TRE.
    """
    return min(loo_results, key=lambda lam: loo_results[lam]["mean"])


# ---------------------------------------------------------------------------
# Iterative LOO outlier rejection
# ---------------------------------------------------------------------------


def iterative_loo_rejection(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    regularization: float = 0.1,
    outlier_factor: float = 2.0,
    min_threshold_px: float = 1.0,
    min_landmarks: int = 4,
    max_iterations: int = 10,
    progress_cb=None,
) -> dict:
    """Iteratively remove landmarks whose LOO TRE exceeds a dynamic threshold.

    At each iteration, a TPS LOO TRE is computed for every landmark.  Any
    point whose error exceeds ``outlier_factor × median_LOO_TRE`` is flagged
    as an outlier and removed.  The process repeats until no outliers remain,
    the landmark count would fall below *min_landmarks*, or *max_iterations*
    is reached.

    Parameters
    ----------
    src_pts : (K, 2) array-like
        Moving-space control points.
    dst_pts : (K, 2) array-like
        Reference-space control points.
    regularization : float
        TPS bending-energy weight λ used during LOO evaluation.
    outlier_factor : float
        Reject points with LOO TRE > ``outlier_factor × median``.
        Typical value: 2.0.
    min_threshold_px : float
        Absolute lower bound on the rejection threshold (default 1.0 px).
        Prevents spurious rejections when median LOO TRE is near zero
        (e.g. clean affine data with λ > 0).
    min_landmarks : int
        Never reduce the set below this count (default 4, the TPS minimum).
    max_iterations : int
        Safety cap on the number of removal rounds.
    progress_cb : callable(iteration: int, n_removed: int) | None
        Called once per iteration with the 1-based iteration number and the
        number of points removed in that round.

    Returns
    -------
    dict with keys:
        ``"kept_src"``      – (K', 2) surviving source points
        ``"kept_dst"``      – (K', 2) surviving destination points
        ``"kept_indices"``  – list[int] indices into the original arrays
        ``"n_removed"``     – total number of removed landmarks
        ``"converged"``     – True if stopped because no outliers were found
        ``"removal_log"``   – list of per-iteration dicts with keys:
                              ``iteration``, ``n_before``, ``n_removed``,
                              ``threshold_px``, ``median_loo_px``, ``mean_loo_px``
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)

    # Track which original indices are still alive
    live_indices = list(range(len(src)))
    removal_log: List[dict] = []
    converged = False

    for iteration in range(1, max_iterations + 1):
        n = len(live_indices)
        if n < min_landmarks:
            log.warning(
                "[LOO rejection] Only %d landmarks left — stopping before iteration %d.",
                n, iteration,
            )
            break

        cur_src = src[live_indices]
        cur_dst = dst[live_indices]

        # Compute LOO TRE for every current landmark
        loo = np.zeros(n, dtype=np.float64)
        for i in range(n):
            mask = [j for j in range(n) if j != i]
            try:
                wf = TPSWarpField(
                    src_pts=cur_src[mask],
                    dst_pts=cur_dst[mask],
                    regularization=regularization,
                )
                pred = wf.apply_to_points(cur_src[i : i + 1])[0]
                loo[i] = float(np.linalg.norm(pred - cur_dst[i]))
            except Exception:
                loo[i] = np.inf  # degenerate sub-set → always flag

        median_loo = float(np.median(loo))
        mean_loo = float(np.mean(loo[np.isfinite(loo)])) if np.any(np.isfinite(loo)) else np.inf
        threshold = max(outlier_factor * median_loo, min_threshold_px)

        # Determine which local indices are outliers
        outlier_local = np.where(loo > threshold)[0]

        # Guard: removing all outliers must not drop below min_landmarks
        n_to_remove = len(outlier_local)
        if n - n_to_remove < min_landmarks:
            # Keep the best (lowest LOO) points up to the safety limit
            n_can_remove = n - min_landmarks
            if n_can_remove <= 0:
                log.info(
                    "[LOO rejection] Cannot remove any more landmarks "
                    "(min_landmarks=%d reached). Stopping.",
                    min_landmarks,
                )
                break
            # Sort outliers by LOO descending, keep only worst n_can_remove
            outlier_local = outlier_local[np.argsort(loo[outlier_local])[::-1]][:n_can_remove]
            n_to_remove = len(outlier_local)

        entry: dict = {
            "iteration": iteration,
            "n_before": n,
            "n_removed": n_to_remove,
            "threshold_px": float(threshold),
            "median_loo_px": median_loo,
            "mean_loo_px": mean_loo,
        }
        removal_log.append(entry)

        if progress_cb is not None:
            progress_cb(iteration, n_to_remove)

        if n_to_remove == 0:
            converged = True
            log.info(
                "[LOO rejection] Converged after %d iteration(s). "
                "Kept %d / %d landmarks, mean LOO=%.1f px.",
                iteration, n, len(src), mean_loo,
            )
            break

        keep_local = np.ones(n, dtype=bool)
        keep_local[outlier_local] = False
        log.info(
            "[LOO rejection] Iteration %d: removed %d outlier(s) "
            "(threshold=%.1f px, median=%.1f px).",
            iteration, n_to_remove, threshold, median_loo,
        )
        live_indices = [live_indices[j] for j in range(n) if keep_local[j]]

    kept = np.array(live_indices, dtype=int)
    return {
        "kept_src": src[kept],
        "kept_dst": dst[kept],
        "kept_indices": live_indices,
        "n_removed": len(src) - len(live_indices),
        "converged": converged,
        "removal_log": removal_log,
    }
