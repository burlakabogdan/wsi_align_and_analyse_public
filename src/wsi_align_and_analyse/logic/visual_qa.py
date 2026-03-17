"""Visual QA backend utilities.

Pure-numpy functions for compositing WSI tiles in Visual QA modes.
No PyQt6 or GUI dependencies allowed here (logic layer).

Public API
----------
blend_overlay(tile_ref, tile_mov, *, opacity_ref, opacity_mov) -> np.ndarray
    RGB False-Color Overlay: ref→R, mov→G, B=0.

build_checkerboard(tile_ref, tile_mov, *, cell_size_px, offset_x, offset_y,
                   tile_origin_x, tile_origin_y) -> np.ndarray
    Dynamic Checkerboard: alternating cells from ref/mov tiles.

compute_jacobian_map(dvf) -> np.ndarray | None
    Stub: returns None until deformable registration is implemented.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "blend_overlay",
    "build_checkerboard",
    "build_deform_grid",
    "build_jacobian_overlay",
    "compute_jacobian_map",
    "compute_tps_jacobian_stats",
    "classify_jacobian",
    "describe_jacobian_stats",
    "jacobian_to_colormap",
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_gray(tile: np.ndarray) -> np.ndarray:
    """Convert H×W×3 or H×W×4 RGB(A) uint8 tile to H×W uint8 grayscale.

    Uses standard luminance weights (ITU-R BT.601).
    """
    if tile.ndim == 2:
        return tile.astype(np.uint8)

    if tile.shape[2] == 4:
        rgb = tile[:, :, :3]
    else:
        rgb = tile[:, :, :3]

    # ITU-R BT.601 luma
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(gray, 0, 255).astype(np.uint8)


def _ensure_rgb(tile: np.ndarray) -> np.ndarray:
    """Ensure H×W×3 uint8 output regardless of input channels."""
    if tile.ndim == 2:
        return np.stack([tile, tile, tile], axis=2)
    if tile.shape[2] == 4:
        return tile[:, :, :3].copy()
    return tile[:, :, :3].copy()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_deform_grid(
    tile_mov: np.ndarray,
    *,
    grid_step_px: int = 64,
    tile_origin_x: int = 0,
    tile_origin_y: int = 0,
    line_color: tuple = (255, 255, 255),
    line_thickness: int = 1,
    warp_field=None,
    level: int = 0,
) -> np.ndarray:
    """Draw a grid overlay on the moving slide tile.

    When *warp_field* is None, draws a regular (un-deformed) grid.
    When *warp_field* is a TPSWarpField, the grid lines are bent according
    to the warp displacement so misalignment becomes visible.
    

    Parameters
    ----------
    tile_mov : H×W×3 uint8
        Moving slide tile to draw the grid on.
    grid_step_px : int
        Grid cell size in tile pixels.
    tile_origin_x/y : int
        Top-left corner of this tile in the global tile-pixel space,
        so the grid lines align across tile boundaries.
    line_color : (R, G, B)
        Grid line color.
    line_thickness : int
        Grid line thickness in pixels.

    Returns
    -------
    np.ndarray  H×W×3 uint8
    """
    out = _ensure_rgb(tile_mov).copy()
    h, w = out.shape[:2]
    r, g, b = line_color

    try:
        import cv2

        def _draw_grid_on_bgr(img, fore_bgr, shadow_bgr, thick):
            """Draw shadow + foreground grid lines in-place on a BGR image."""
            first_x = grid_step_px - (tile_origin_x % grid_step_px)
            if first_x == grid_step_px:
                first_x = 0
            xs = list(range(first_x, w, grid_step_px))

            first_y = grid_step_px - (tile_origin_y % grid_step_px)
            if first_y == grid_step_px:
                first_y = 0
            ys = list(range(first_y, h, grid_step_px))

            for x in xs:
                cv2.line(img, (x, 0), (x, h - 1), shadow_bgr, thick + 2)
            for y in ys:
                cv2.line(img, (0, y), (w - 1, y), shadow_bgr, thick + 2)
            for x in xs:
                cv2.line(img, (x, 0), (x, h - 1), fore_bgr, thick)
            for y in ys:
                cv2.line(img, (0, y), (w - 1, y), fore_bgr, thick)

        # Deformed grid uses yellow to visually distinguish from regular white grid
        if warp_field is not None:
            fore_bgr   = (0, 220, 255)   # yellow in BGR
        else:
            fore_bgr   = (b, g, r)   # RGB→BGR
        shadow_bgr = (0, 0, 0)

        if warp_field is not None:
            # --- Deformed grid: transform grid line intersection points via warp field ---
            # Only grid nodes are warped (not every pixel), avoiding TPS extrapolation
            # instability between control points.
            try:
                downsample = warp_field.level_downsamples[level] if hasattr(
                    warp_field, "level_downsamples") else (2 ** level)
            except (IndexError, TypeError):
                downsample = 2 ** level

            bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

            # Compute grid line positions in tile-pixel space
            first_x = grid_step_px - (tile_origin_x % grid_step_px)
            if first_x == grid_step_px:
                first_x = 0
            xs = list(range(first_x, w + grid_step_px, grid_step_px))

            first_y = grid_step_px - (tile_origin_y % grid_step_px)
            if first_y == grid_step_px:
                first_y = 0
            ys = list(range(first_y, h + grid_step_px, grid_step_px))

            # Build all grid intersection points in level-0 coords
            pts_tile = []
            for gx in xs:
                for gy in ys:
                    # level-0 coords
                    pts_tile.append([(tile_origin_x + gx) * downsample,
                                     (tile_origin_y + gy) * downsample])
            pts_arr = np.array(pts_tile, dtype=np.float64)

            try:
                warped_arr = warp_field.apply_to_points(pts_arr)
                # Convert back to tile-pixel coords
                dx_pts = (warped_arr[:, 0] - pts_arr[:, 0]) / downsample
                dy_pts = (warped_arr[:, 1] - pts_arr[:, 1]) / downsample
                # Clamp to reasonable range (avoid TPS explosion outside convex hull)
                max_disp = grid_step_px * 2
                dx_pts = np.clip(dx_pts, -max_disp, max_disp)
                dy_pts = np.clip(dy_pts, -max_disp, max_disp)
                # Build lookup: (xi, yi) -> (deformed_x, deformed_y) in tile coords
                idx = 0
                node_map = {}
                for i, gx in enumerate(xs):
                    for j, gy in enumerate(ys):
                        node_map[(i, j)] = (gx + dx_pts[idx], gy + dy_pts[idx])
                        idx += 1

                def _pt(i, j):
                    nx, ny = node_map[(i, j)]
                    return (int(round(nx)), int(round(ny)))

                # Draw deformed vertical lines (connect nodes along same x-column)
                for i in range(len(xs)):
                    for j in range(len(ys) - 1):
                        p1 = _pt(i, j)
                        p2 = _pt(i, j + 1)
                        cv2.line(bgr, p1, p2, shadow_bgr, line_thickness + 2)
                for i in range(len(xs)):
                    for j in range(len(ys) - 1):
                        p1 = _pt(i, j)
                        p2 = _pt(i, j + 1)
                        cv2.line(bgr, p1, p2, fore_bgr, line_thickness)

                # Draw deformed horizontal lines (connect nodes along same y-row)
                for j in range(len(ys)):
                    for i in range(len(xs) - 1):
                        p1 = _pt(i, j)
                        p2 = _pt(i + 1, j)
                        cv2.line(bgr, p1, p2, shadow_bgr, line_thickness + 2)
                for j in range(len(ys)):
                    for i in range(len(xs) - 1):
                        p1 = _pt(i, j)
                        p2 = _pt(i + 1, j)
                        cv2.line(bgr, p1, p2, fore_bgr, line_thickness)

            except Exception as _e:
                log.warning("build_deform_grid warp failed: %s", _e)
                _draw_grid_on_bgr(bgr, fore_bgr, shadow_bgr, line_thickness)

            out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            # --- Regular grid ---
            bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            _draw_grid_on_bgr(bgr, fore_bgr, shadow_bgr, line_thickness)
            out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    except ImportError:
        first_x = grid_step_px - (tile_origin_x % grid_step_px)
        if first_x == grid_step_px:
            first_x = 0
        for x in range(first_x, w, grid_step_px):
            out[:, x] = (r, g, b)
        first_y = grid_step_px - (tile_origin_y % grid_step_px)
        if first_y == grid_step_px:
            first_y = 0
        for y in range(first_y, h, grid_step_px):
            out[y, :] = (r, g, b)

    return out


def blend_overlay(
    tile_ref: np.ndarray,
    tile_mov: np.ndarray,
    *,
    opacity_ref: float = 1.0,
    opacity_mov: float = 1.0,
) -> np.ndarray:
    """RGB False-Color Overlay composite.

    Parameters
    ----------
    tile_ref : np.ndarray
        Reference tile, uint8 H×W×3 (or H×W×4, or H×W grayscale).
    tile_mov : np.ndarray
        Moving/registered tile, same shape requirement as *tile_ref*.
    opacity_ref : float
        Multiplicative weight for the Reference channel (0.0–1.0).
    opacity_mov : float
        Multiplicative weight for the Moving channel (0.0–1.0).

    Returns
    -------
    np.ndarray
        H×W×3 uint8 image.  Perfectly aligned identical structures appear
        yellow (R=G=gray, B=0).  Mis-aligned structures show red/green fringing.
    """
    if not (0.0 <= opacity_ref <= 1.0):
        raise ValueError(f"opacity_ref must be in [0, 1], got {opacity_ref}")
    if not (0.0 <= opacity_mov <= 1.0):
        raise ValueError(f"opacity_mov must be in [0, 1], got {opacity_mov}")

    gray_ref = _to_gray(tile_ref).astype(np.float32)
    gray_mov = _to_gray(tile_mov).astype(np.float32)

    # Resize mov to match ref if shapes differ (safety guard)
    if gray_ref.shape != gray_mov.shape:
        from PIL import Image as _PILImage  # local import to keep module lightweight
        h, w = gray_ref.shape
        pil_mov = _PILImage.fromarray(gray_mov.astype(np.uint8))
        pil_mov = pil_mov.resize((w, h), _PILImage.LANCZOS)
        gray_mov = np.asarray(pil_mov, dtype=np.float32)

    r_channel = np.clip(gray_ref * opacity_ref, 0, 255).astype(np.uint8)
    g_channel = np.clip(gray_mov * opacity_mov, 0, 255).astype(np.uint8)
    b_channel = np.zeros_like(r_channel)

    return np.stack([r_channel, g_channel, b_channel], axis=2)


def build_checkerboard(
    tile_ref: np.ndarray,
    tile_mov: np.ndarray,
    *,
    cell_size_px: int = 256,
    offset_x: int = 0,
    offset_y: int = 0,
    tile_origin_x: int = 0,
    tile_origin_y: int = 0,
) -> np.ndarray:
    """Dynamic Checkerboard composite.

    Builds a checkerboard pattern where even cells (in global grid space)
    show *tile_ref* and odd cells show *tile_mov*.

    Parameters
    ----------
    tile_ref : np.ndarray
        Reference tile, uint8 H×W×3 (or compatible).
    tile_mov : np.ndarray
        Moving/registered tile, same spatial size as *tile_ref*.
    cell_size_px : int
        Side length of each checkerboard cell in pixels (64–1024).
    offset_x, offset_y : int
        Global grid shift in pixels.  Allows the user to interactively
        slide the checkerboard grid to inspect tile boundaries.
    tile_origin_x, tile_origin_y : int
        Top-left corner of this tile in the global (scene) coordinate
        system.  Used so the checkerboard pattern is globally consistent
        across all tiles rendered at the same time.

    Returns
    -------
    np.ndarray
        H×W×3 uint8 composite image.
    """
    if cell_size_px < 1:
        raise ValueError(f"cell_size_px must be >= 1, got {cell_size_px}")

    ref_rgb = _ensure_rgb(tile_ref)
    mov_rgb = _ensure_rgb(tile_mov)

    if ref_rgb.shape != mov_rgb.shape:
        from PIL import Image as _PILImage
        h, w = ref_rgb.shape[:2]
        pil_mov = _PILImage.fromarray(mov_rgb)
        pil_mov = pil_mov.resize((w, h), _PILImage.LANCZOS)
        mov_rgb = np.asarray(pil_mov, dtype=np.uint8)

    h, w = ref_rgb.shape[:2]

    # Build per-pixel row/col indices in the global coordinate system
    global_row = np.arange(h, dtype=np.int32) + tile_origin_y - offset_y
    global_col = np.arange(w, dtype=np.int32) + tile_origin_x - offset_x

    # Cell index (floor division) — parity determines which slide shows
    cell_row = global_row // cell_size_px  # shape (H,)
    cell_col = global_col // cell_size_px  # shape (W,)

    # Broadcast to H×W mask: True = ref, False = mov
    mask = ((cell_row[:, np.newaxis] + cell_col[np.newaxis, :]) % 2 == 0)  # H×W bool

    # Composite
    result = np.where(mask[:, :, np.newaxis], ref_rgb, mov_rgb)
    return result.astype(np.uint8)


def compute_jacobian_map(
    dvf: np.ndarray,
    *,
    spacing_px: float = 1.0,
) -> Optional[np.ndarray]:
    """Compute Jacobian determinant map from a dense displacement vector field.

    For a deformation field φ(x,y) = (x + u_x, y + u_y) the Jacobian is:

        J = det | 1 + ∂u_x/∂x    ∂u_x/∂y |
                |   ∂u_y/∂x    1 + ∂u_y/∂y |

    Parameters
    ----------
    dvf : np.ndarray
        Dense displacement vector field, shape H×W×2 (float).
        Channel 0 = u_x (horizontal displacement),
        Channel 1 = u_y (vertical displacement).

    Returns
    -------
    np.ndarray | None
        H×W float32 array of Jacobian determinant values, or None if
        *dvf* is None (deformable registration not yet available).

    Notes
    -----
    |J| < 1  → local compression (blue in heatmap)
    |J| > 1  → local expansion  (red in heatmap)
    |J| ≤ 0  → topology inversion / fold (yellow/black — critical error)
    """
    if dvf is None:
        return None

    if dvf.ndim != 3 or dvf.shape[2] != 2:
        raise ValueError(f"dvf must be H×W×2, got shape {dvf.shape}")

    ux = dvf[:, :, 0].astype(np.float64)
    uy = dvf[:, :, 1].astype(np.float64)

    # Numerical gradients (central differences, numpy default)
    spacing = float(max(spacing_px, 1.0))
    dux_dy, dux_dx = np.gradient(ux, spacing, spacing)
    duy_dy, duy_dx = np.gradient(uy, spacing, spacing)

    j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
    return j.astype(np.float32)


def classify_jacobian(jmap: np.ndarray) -> dict:
    """Classify a Jacobian determinant map into summary statistics.

    Parameters
    ----------
    jmap : np.ndarray
        H×W float32 Jacobian determinant map (from ``compute_jacobian_map``).

    Returns
    -------
    dict with keys::

        n_total       – total pixel count
        n_fold        – pixels where J ≤ 0 (topology inversion / fold)
        n_compress    – pixels where 0 < J < 1 (local compression)
        n_normal      – pixels where J ≈ 1 (0.9 ≤ J ≤ 1.1)
        n_expand      – pixels where J > 1.1 (local expansion)
        pct_fold      – percentage of fold pixels
        mean_j        – mean Jacobian determinant
        min_j         – minimum Jacobian determinant
        max_j         – maximum Jacobian determinant
        has_folds     – bool, True if any topology inversions exist
    """
    flat = jmap.ravel().astype(np.float64)
    n_total = int(flat.size)

    n_fold     = int(np.sum(flat <= 0.0))
    n_compress = int(np.sum((flat > 0.0) & (flat < 0.9)))
    n_normal   = int(np.sum((flat >= 0.9) & (flat <= 1.1)))
    n_expand   = int(np.sum(flat > 1.1))
    significance_threshold = 0.01
    abs_dev = np.abs(flat - 1.0)
    n_significant = int(np.sum(abs_dev >= significance_threshold))

    return {
        "n_total":    n_total,
        "n_fold":     n_fold,
        "n_compress": n_compress,
        "n_normal":   n_normal,
        "n_expand":   n_expand,
        "n_significant": n_significant,
        "pct_fold":   100.0 * n_fold / max(n_total, 1),
        "pct_significant": 100.0 * n_significant / max(n_total, 1),
        "mean_j":     float(np.mean(flat)),
        "min_j":      float(np.min(flat)),
        "max_j":      float(np.max(flat)),
        "max_abs_dev": float(np.max(abs_dev)),
        "significance_threshold": significance_threshold,
        "has_folds":  n_fold > 0,
    }


def compute_tps_jacobian_stats(
    warp_field,
    *,
    ref_width: int | None = None,
    ref_height: int | None = None,
    max_side_samples: int = 512,
) -> Optional[dict]:
    """Compute Jacobian summary stats for a TPS warp over the landmark ROI."""
    if warp_field is None:
        return None

    dst_pts = getattr(warp_field, "dst_pts", None)
    if dst_pts is None:
        raise ValueError("warp_field must expose destination landmark points via dst_pts.")

    dst = np.asarray(dst_pts, dtype=np.float64)
    if dst.ndim != 2 or dst.shape[1] != 2 or dst.shape[0] < 3:
        raise ValueError(f"dst_pts must have shape (N, 2) with N >= 3, got {dst.shape}")

    min_xy = np.floor(dst.min(axis=0))
    max_xy = np.ceil(dst.max(axis=0))
    bbox_w = max(float(max_xy[0] - min_xy[0]), 1.0)
    bbox_h = max(float(max_xy[1] - min_xy[1]), 1.0)
    pad = max(512.0, 0.1 * max(bbox_w, bbox_h))

    origin_x = int(min_xy[0] - pad)
    origin_y = int(min_xy[1] - pad)
    width = int(bbox_w + 2 * pad)
    height = int(bbox_h + 2 * pad)

    if ref_width is not None and ref_height is not None:
        max_w = max(int(ref_width), 1)
        max_h = max(int(ref_height), 1)
        origin_x = max(0, min(origin_x, max_w - 1))
        origin_y = max(0, min(origin_y, max_h - 1))
        width = max(1, min(width, max_w - origin_x))
        height = max(1, min(height, max_h - origin_y))

    step_px = max(1, int(np.ceil(max(width, height) / float(max_side_samples))))
    dvf = warp_field.compute_dense_dvf_region(
        origin_x,
        origin_y,
        width,
        height,
        step_px=step_px,
    )
    jmap = compute_jacobian_map(dvf, spacing_px=step_px)
    if jmap is None:
        return None

    stats = classify_jacobian(jmap)
    stats["roi_origin_x"] = origin_x
    stats["roi_origin_y"] = origin_y
    stats["roi_width"] = width
    stats["roi_height"] = height
    stats["roi_step_px"] = step_px
    return stats


def describe_jacobian_stats(stats: dict) -> str:
    """Return a short human-readable summary for Jacobian QA results."""
    if stats.get("has_folds", False):
        return "Topology inversions detected; review landmarks or increase regularization."

    min_j = float(stats.get("min_j", 1.0))
    max_j = float(stats.get("max_j", 1.0))
    max_abs_dev = float(stats.get("max_abs_dev", max(abs(min_j - 1.0), abs(max_j - 1.0))))
    threshold = float(stats.get("significance_threshold", 0.01))

    if max_abs_dev < 0.005:
        return "Near-rigid warp; only minimal local area change detected."
    if max_abs_dev < threshold:
        return "Near-rigid warp; only subtle local area change detected."

    has_compression = min_j < 1.0 - threshold
    has_expansion = max_j > 1.0 + threshold

    if has_compression and not has_expansion:
        return "Near-rigid warp; only mild local compression detected."
    if has_expansion and not has_compression:
        return "Near-rigid warp; only mild local expansion detected."
    if has_compression and has_expansion:
        return "Mixed local compression and expansion detected within the landmark ROI."
    return "Warp is stable; only localized low-amplitude area changes detected."


def _jacobian_dynamic_clip_range(jmap: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(jmap, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return (0.95, 1.05)
    j_min = float(np.min(finite))
    j_max = float(np.max(finite))
    if abs(j_max - j_min) < 1e-6:
        pad = max(abs(j_max - 1.0), 0.01)
        return (1.0 - pad, 1.0 + pad)
    j_min = min(j_min, 1.0 - 1e-6)
    j_max = max(j_max, 1.0 + 1e-6)
    return (j_min, j_max)


def jacobian_to_colormap(jmap: np.ndarray, clip_range: tuple | None = None) -> np.ndarray:
    """Convert a Jacobian determinant map to an RGB heatmap.

    Color scheme (diverging blue→light-gray→red, with black for folds):
    - J ≤ 0   → black         (topology inversion / fold — critical)
    - J < 1   → blue gradient (local compression)
    - J ≈ 1   → light gray    (near-rigid / stable)
    - J > 1   → red gradient  (local expansion)

    Parameters
    ----------
    jmap : np.ndarray
        H×W float32 Jacobian determinant map.
    clip_range : tuple (min, max)
        Range of J values mapped to full colour scale.
        Values outside are clipped.

    Returns
    -------
    np.ndarray
        H×W×3 uint8 RGB image.
    """
    if clip_range is None:
        clip_range = _jacobian_dynamic_clip_range(jmap)
    j_min, j_max = float(clip_range[0]), float(clip_range[1])
    j_mid = 1.0
    j_min = min(j_min, j_mid - 1e-6)
    j_max = max(j_max, j_mid + 1e-6)

    h, w = jmap.shape
    j = jmap.astype(np.float64)

    # Visible neutral so a near-rigid field does not look like a blank white screen.
    neutral = np.array([232.0, 232.0, 232.0], dtype=np.float64)
    blue = np.array([74.0, 108.0, 247.0], dtype=np.float64)
    red = np.array([217.0, 75.0, 75.0], dtype=np.float64)

    rgb = np.broadcast_to(neutral, (h, w, 3)).copy()

    # ---- fold pixels → black ----
    fold_mask = j <= 0.0

    # ---- compression: j in (0, 1) → blue to neutral ----
    comp_mask = (j > 0.0) & (j < j_mid)
    if np.any(comp_mask):
        t = np.clip((j[comp_mask] - j_min) / max(j_mid - j_min, 1e-9), 0.0, 1.0)
        rgb[comp_mask] = blue * (1.0 - t[:, np.newaxis]) + neutral * t[:, np.newaxis]

    # ---- expansion: j > 1 → neutral to red ----
    exp_mask = j > j_mid
    if np.any(exp_mask):
        t = np.clip((j[exp_mask] - j_mid) / max(j_max - j_mid, 1e-9), 0.0, 1.0)
        rgb[exp_mask] = neutral * (1.0 - t[:, np.newaxis]) + red * t[:, np.newaxis]

    # ---- folds → black (override) ----
    rgb[fold_mask] = [0.0, 0.0, 0.0]

    return rgb.astype(np.uint8)


def build_jacobian_overlay(
    base_tile: np.ndarray,
    jmap: np.ndarray,
    *,
    clip_range: tuple | None = None,
    significance_threshold: float = 0.01,
) -> np.ndarray:
    """Overlay Jacobian heatmap on tissue and outline significant deviations."""
    base_rgb = _ensure_rgb(base_tile).astype(np.float32)
    heat_rgb = jacobian_to_colormap(jmap, clip_range=clip_range).astype(np.float32)

    deviation = np.abs(jmap.astype(np.float32) - 1.0)
    max_dev = float(np.max(deviation)) if deviation.size else 0.0
    if max_dev <= 1e-9:
        return base_rgb.astype(np.uint8)

    soft_floor = min(significance_threshold * 0.25, max_dev)
    denom = max(max_dev - soft_floor, 1e-6)
    strength = np.clip((deviation - soft_floor) / denom, 0.0, 1.0)
    alpha = 0.15 + 0.55 * strength
    alpha[deviation <= soft_floor] = 0.0
    alpha[jmap <= 0.0] = 0.85

    overlay = base_rgb * (1.0 - alpha[:, :, None]) + heat_rgb * alpha[:, :, None]
    out = np.clip(overlay, 0, 255).astype(np.uint8)

    significant_mask = (deviation >= significance_threshold) | (jmap <= 0.0)
    if np.any(significant_mask):
        try:
            import cv2

            mask_u8 = significant_mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(out, contours, -1, (255, 214, 10), 1)
        except ImportError:
            edge = significant_mask.copy()
            edge[1:, :] |= significant_mask[1:, :] != significant_mask[:-1, :]
            edge[:, 1:] |= significant_mask[:, 1:] != significant_mask[:, :-1]
            out[edge] = np.array([255, 214, 10], dtype=np.uint8)

    return out
