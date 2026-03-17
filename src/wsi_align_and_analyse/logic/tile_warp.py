"""Shared helpers for warping moving tiles into reference space."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .warp_field import AffineWarpField, TPSWarpField, WarpField


@dataclass(frozen=True)
class SourcePatchRequest:
    """A moving-slide patch to read before warping into a destination tile."""

    source_origin_x: int
    source_origin_y: int
    source_width_px: int
    source_height_px: int
    crop_left: int = 0
    crop_top: int = 0
    output_width: int = 0
    output_height: int = 0


def _inverse_tps(warp_field: TPSWarpField) -> TPSWarpField:
    return TPSWarpField(
        src_pts=warp_field.dst_pts,
        dst_pts=warp_field.src_pts,
        source_resolution=warp_field.source_resolution,
        regularization=warp_field.regularization,
    )


def _apply_affine_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    hom = np.hstack([points, ones])
    return hom @ matrix.T


def _resolve_ref_to_mov_points(
    ref_query: np.ndarray,
    *,
    affine_matrix: Optional[np.ndarray] = None,
    warp_field: Optional[WarpField] = None,
) -> np.ndarray:
    if isinstance(warp_field, TPSWarpField):
        return _inverse_tps(warp_field).apply_to_points(ref_query)

    if isinstance(warp_field, AffineWarpField):
        m00, m01, m02, m10, m11, m12 = warp_field.to_flat()
        forward = np.array(
            [[m00, m01, m02], [m10, m11, m12], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        inverse = np.linalg.inv(forward)[:2, :]
        return _apply_affine_points(inverse, ref_query)

    if affine_matrix is not None:
        matrix = np.asarray(affine_matrix, dtype=np.float64)
        if matrix.shape != (2, 3):
            raise ValueError(f"affine_matrix must be shape (2, 3), got {matrix.shape}")
        return _apply_affine_points(matrix, ref_query)

    return ref_query


def compute_moving_source_patch_bounds(
    *,
    dest_tile_origin_x: int,
    dest_tile_origin_y: int,
    dest_width_px: int,
    dest_height_px: int,
    downsample: float,
    slide_width: int,
    slide_height: int,
    affine_matrix: Optional[np.ndarray] = None,
    warp_field: Optional[WarpField] = None,
    halo_px: int = 32,
    interpolation_margin_px: Optional[float] = None,
    sampling_grid_size: int = 3,
) -> SourcePatchRequest:
    """Return the moving-slide patch required to render one destination tile."""
    ds = float(max(downsample, 1.0))
    out_w = max(1, int(dest_width_px))
    out_h = max(1, int(dest_height_px))
    interp_margin = float(interpolation_margin_px if interpolation_margin_px is not None else 2.0 * ds)

    dest_min_x = float(dest_tile_origin_x) - float(halo_px)
    dest_min_y = float(dest_tile_origin_y) - float(halo_px)
    dest_max_x = float(dest_tile_origin_x) + float(max(out_w - 1, 0)) * ds + float(halo_px)
    dest_max_y = float(dest_tile_origin_y) + float(max(out_h - 1, 0)) * ds + float(halo_px)

    grid_n = max(2, int(sampling_grid_size))
    xs = np.linspace(dest_min_x, dest_max_x, num=grid_n, dtype=np.float64)
    ys = np.linspace(dest_min_y, dest_max_y, num=grid_n, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    ref_query = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    mov_query = _resolve_ref_to_mov_points(
        ref_query,
        affine_matrix=affine_matrix,
        warp_field=warp_field,
    )

    min_x = float(np.min(mov_query[:, 0])) - interp_margin
    min_y = float(np.min(mov_query[:, 1])) - interp_margin
    max_x = float(np.max(mov_query[:, 0])) + interp_margin
    max_y = float(np.max(mov_query[:, 1])) + interp_margin

    origin_x = int(np.floor(min_x / ds) * ds)
    origin_y = int(np.floor(min_y / ds) * ds)
    step_px = int(np.ceil(ds))
    end_x = int(np.ceil(max_x / ds) * ds) + step_px
    end_y = int(np.ceil(max_y / ds) * ds) + step_px

    max_slide_x = max(1, int(slide_width))
    max_slide_y = max(1, int(slide_height))
    origin_x = min(max(origin_x, 0), max_slide_x - 1)
    origin_y = min(max(origin_y, 0), max_slide_y - 1)
    end_x = min(max(end_x, origin_x + step_px), max_slide_x)
    end_y = min(max(end_y, origin_y + step_px), max_slide_y)

    width_px = max(1, int(np.floor((end_x - origin_x) / ds)))
    height_px = max(1, int(np.floor((end_y - origin_y) / ds)))

    return SourcePatchRequest(
        source_origin_x=origin_x,
        source_origin_y=origin_y,
        source_width_px=width_px,
        source_height_px=height_px,
        crop_left=0,
        crop_top=0,
        output_width=out_w,
        output_height=out_h,
    )


def warp_tile_to_reference(
    source_patch: np.ndarray,
    *,
    dest_tile_origin_x: int,
    dest_tile_origin_y: int,
    source_patch_origin_x: int,
    source_patch_origin_y: int,
    downsample: float,
    affine_matrix: Optional[np.ndarray] = None,
    warp_field: Optional[WarpField] = None,
    output_shape: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Warp a moving patch so its output aligns with a reference tile window."""
    try:
        import cv2
    except ImportError:
        return source_patch

    patch = np.ascontiguousarray(source_patch)
    src_h, src_w = patch.shape[:2]
    ds = float(max(downsample, 1.0))
    out_h, out_w = output_shape if output_shape is not None else (src_h, src_w)
    out_h = max(1, int(out_h))
    out_w = max(1, int(out_w))

    xs = np.arange(out_w, dtype=np.float64) * ds + float(dest_tile_origin_x)
    ys = np.arange(out_h, dtype=np.float64) * ds + float(dest_tile_origin_y)
    grid_x, grid_y = np.meshgrid(xs, ys)
    ref_query = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    mov_query = _resolve_ref_to_mov_points(
        ref_query,
        affine_matrix=affine_matrix,
        warp_field=warp_field,
    )

    map_x = ((mov_query[:, 0] - float(source_patch_origin_x)) / ds).reshape(out_h, out_w).astype(np.float32)
    map_y = ((mov_query[:, 1] - float(source_patch_origin_y)) / ds).reshape(out_h, out_w).astype(np.float32)

    if patch.ndim == 2:
        border_value = 255
    else:
        channels = patch.shape[2]
        border_value = tuple([255] * channels)

    return cv2.remap(
        patch,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
