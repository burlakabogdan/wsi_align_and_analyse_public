from __future__ import annotations

import numpy as np
import pytest

from wsi_align_and_analyse.logic.tile_warp import (
    compute_moving_source_patch_bounds,
    warp_tile_to_reference,
)
from wsi_align_and_analyse.logic.warp_field import TPSWarpField


cv2 = pytest.importorskip("cv2")


def test_affine_tile_warp_supports_separate_source_and_destination_origins() -> None:
    canvas = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    source_patch = canvas[4:36, 10:42]
    M = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 4.0]], dtype=np.float64)

    warped = warp_tile_to_reference(
        source_patch,
        dest_tile_origin_x=0,
        dest_tile_origin_y=0,
        source_patch_origin_x=10,
        source_patch_origin_y=4,
        downsample=1.0,
        affine_matrix=M,
        output_shape=(8, 8),
    )
    expected = canvas[4:12, 10:18]

    np.testing.assert_array_equal(warped, expected)


def test_tps_tile_warp_uses_source_patch_origin_for_inverse_mapping() -> None:
    canvas = np.arange(80 * 80 * 3, dtype=np.uint8).reshape(80, 80, 3)
    source_patch = canvas[3:35, 5:37]
    src = np.array([[5.0, 3.0], [36.0, 3.0], [5.0, 34.0], [36.0, 34.0]], dtype=np.float64)
    dst = src - np.array([5.0, 3.0], dtype=np.float64)
    wf = TPSWarpField(src_pts=src, dst_pts=dst)

    warped = warp_tile_to_reference(
        source_patch,
        dest_tile_origin_x=0,
        dest_tile_origin_y=0,
        source_patch_origin_x=5,
        source_patch_origin_y=3,
        downsample=1.0,
        warp_field=wf,
        output_shape=(12, 14),
    )
    expected = canvas[3:15, 5:19]

    assert warped.shape == expected.shape
    assert warped.dtype == expected.dtype
    np.testing.assert_allclose(warped, expected, atol=1)


def test_compute_moving_source_patch_bounds_for_affine_translation() -> None:
    req = compute_moving_source_patch_bounds(
        dest_tile_origin_x=0,
        dest_tile_origin_y=0,
        dest_width_px=16,
        dest_height_px=12,
        downsample=1.0,
        slide_width=256,
        slide_height=256,
        affine_matrix=np.array([[1.0, 0.0, 24.0], [0.0, 1.0, 12.0]], dtype=np.float64),
        halo_px=0,
        interpolation_margin_px=0,
        sampling_grid_size=3,
    )

    assert req.source_origin_x == 24
    assert req.source_origin_y == 12
    assert req.source_width_px >= 16
    assert req.source_height_px >= 12
    assert req.output_width == 16
    assert req.output_height == 12


def test_compute_moving_source_patch_bounds_clamps_to_slide_bounds() -> None:
    req = compute_moving_source_patch_bounds(
        dest_tile_origin_x=180,
        dest_tile_origin_y=190,
        dest_width_px=32,
        dest_height_px=24,
        downsample=1.0,
        slide_width=200,
        slide_height=210,
        affine_matrix=np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 6.0]], dtype=np.float64),
        halo_px=0,
        interpolation_margin_px=0,
        sampling_grid_size=3,
    )

    assert req.source_origin_x >= 0
    assert req.source_origin_y >= 0
    assert req.source_origin_x + req.source_width_px <= 200
    assert req.source_origin_y + req.source_height_px <= 210
