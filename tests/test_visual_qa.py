"""Unit tests for logic.visual_qa backend functions.

Run with:
    pytest tests/test_visual_qa.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from wsi_align_and_analyse.logic.warp_field import TPSWarpField
from wsi_align_and_analyse.logic.visual_qa import (
    blend_overlay,
    build_checkerboard,
    build_jacobian_overlay,
    compute_jacobian_map,
    compute_tps_jacobian_stats,
    describe_jacobian_stats,
    jacobian_to_colormap,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _solid_rgb(h: int, w: int, r: int, g: int, b: int) -> np.ndarray:
    """Create a solid-color H×W×3 uint8 tile."""
    tile = np.zeros((h, w, 3), dtype=np.uint8)
    tile[:, :, 0] = r
    tile[:, :, 1] = g
    tile[:, :, 2] = b
    return tile


def _gray_rgb(h: int, w: int, value: int) -> np.ndarray:
    """Create a uniform-gray H×W×3 uint8 tile."""
    return _solid_rgb(h, w, value, value, value)


# ---------------------------------------------------------------------------
# blend_overlay
# ---------------------------------------------------------------------------

class TestBlendOverlay:

    def test_identical_gray_tiles_produce_yellow(self):
        """When ref and mov are identical gray tiles, output must be yellow.

        Yellow in RGB = (gray, gray, 0).  The overlay maps:
          R-channel ← ref grayscale × opacity_ref
          G-channel ← mov grayscale × opacity_mov
          B-channel = 0
        So equal inputs at full opacity → R == G (≈ yellow).
        """
        tile = _gray_rgb(32, 32, 128)
        result = blend_overlay(tile, tile, opacity_ref=1.0, opacity_mov=1.0)

        assert result.shape == (32, 32, 3)
        assert result.dtype == np.uint8
        # R and G must be equal (≈ 128)
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
        # B must be zero
        np.testing.assert_array_equal(result[:, :, 2], 0)

    def test_only_ref_visible_when_mov_opacity_zero(self):
        """With opacity_mov=0 only the reference channel (red) should be active."""
        ref = _gray_rgb(16, 16, 200)
        mov = _gray_rgb(16, 16, 200)
        result = blend_overlay(ref, mov, opacity_ref=1.0, opacity_mov=0.0)

        # G (mov channel) must be zero, R must be non-zero
        np.testing.assert_array_equal(result[:, :, 1], 0)
        assert result[:, :, 0].mean() > 0

    def test_only_mov_visible_when_ref_opacity_zero(self):
        """With opacity_ref=0 only the moving channel (green) should be active."""
        ref = _gray_rgb(16, 16, 200)
        mov = _gray_rgb(16, 16, 200)
        result = blend_overlay(ref, mov, opacity_ref=0.0, opacity_mov=1.0)

        np.testing.assert_array_equal(result[:, :, 0], 0)
        assert result[:, :, 1].mean() > 0

    def test_blue_channel_always_zero(self):
        """The B channel of the overlay must always be zero."""
        ref = _gray_rgb(8, 8, 100)
        mov = _gray_rgb(8, 8, 150)
        result = blend_overlay(ref, mov)
        np.testing.assert_array_equal(result[:, :, 2], 0)

    def test_output_shape_matches_input(self):
        h, w = 64, 48
        ref = _gray_rgb(h, w, 100)
        mov = _gray_rgb(h, w, 80)
        result = blend_overlay(ref, mov)
        assert result.shape == (h, w, 3)

    def test_invalid_opacity_raises(self):
        tile = _gray_rgb(4, 4, 100)
        with pytest.raises(ValueError):
            blend_overlay(tile, tile, opacity_ref=1.5)
        with pytest.raises(ValueError):
            blend_overlay(tile, tile, opacity_mov=-0.1)

    def test_accepts_rgba_input(self):
        """RGBA (4-channel) tiles should be handled transparently."""
        rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        rgba[:, :, :3] = 128
        rgba[:, :, 3] = 255
        result = blend_overlay(rgba, rgba)
        assert result.shape == (16, 16, 3)

    def test_accepts_grayscale_input(self):
        """2-D grayscale tiles (H×W) should be handled."""
        gray = np.full((16, 16), 100, dtype=np.uint8)
        result = blend_overlay(gray, gray)
        assert result.shape == (16, 16, 3)
        # R == G since identical gray inputs
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])


# ---------------------------------------------------------------------------
# build_checkerboard
# ---------------------------------------------------------------------------

class TestBuildCheckerboard:

    def test_output_shape_and_dtype(self):
        ref = _solid_rgb(64, 64, 255, 0, 0)   # red
        mov = _solid_rgb(64, 64, 0, 0, 255)   # blue
        result = build_checkerboard(ref, mov, cell_size_px=32)
        assert result.shape == (64, 64, 3)
        assert result.dtype == np.uint8

    def test_top_left_cell_is_ref_at_zero_offset(self):
        """Cell (0,0) is even → should show reference slide."""
        ref = _solid_rgb(64, 64, 255, 0, 0)   # red
        mov = _solid_rgb(64, 64, 0, 0, 255)   # blue
        result = build_checkerboard(
            ref, mov,
            cell_size_px=32,
            offset_x=0, offset_y=0,
            tile_origin_x=0, tile_origin_y=0,
        )
        # Top-left pixel → cell (0,0) → even → ref (red)
        assert result[0, 0, 0] == 255   # R
        assert result[0, 0, 2] == 0     # B

    def test_second_cell_is_mov(self):
        """Cell (0,1) is odd → should show moving slide."""
        ref = _solid_rgb(128, 128, 255, 0, 0)
        mov = _solid_rgb(128, 128, 0, 0, 255)
        cell = 32
        result = build_checkerboard(ref, mov, cell_size_px=cell)
        # Pixel at (0, cell) belongs to cell (0, 1) → odd → mov (blue)
        assert result[0, cell, 2] == 255   # B
        assert result[0, cell, 0] == 0     # R

    def test_grid_shift_flips_cells(self):
        """Shifting by exactly one cell-width should flip ref↔mov."""
        cell = 32
        ref = _solid_rgb(64, 64, 255, 0, 0)
        mov = _solid_rgb(64, 64, 0, 0, 255)

        result_no_shift = build_checkerboard(ref, mov, cell_size_px=cell)
        result_shifted = build_checkerboard(
            ref, mov, cell_size_px=cell, offset_x=cell, offset_y=0
        )

        # In top-left pixel: no-shift=ref(red), shifted=mov(blue)
        assert result_no_shift[0, 0, 0] == 255  # ref→red
        assert result_shifted[0, 0, 2] == 255   # mov→blue

    def test_invalid_cell_size_raises(self):
        tile = _solid_rgb(32, 32, 128, 128, 128)
        with pytest.raises(ValueError):
            build_checkerboard(tile, tile, cell_size_px=0)

    def test_global_origin_offset(self):
        """tile_origin ensures global consistency across adjacent tiles."""
        cell = 64
        ref = _solid_rgb(64, 64, 255, 0, 0)
        mov = _solid_rgb(64, 64, 0, 0, 255)

        # Tile at global x=0: top-left pixel in cell (0,0) → ref
        t0 = build_checkerboard(ref, mov, cell_size_px=cell,
                                 tile_origin_x=0, tile_origin_y=0)
        # Tile at global x=cell: top-left pixel in cell (0,1) → mov
        t1 = build_checkerboard(ref, mov, cell_size_px=cell,
                                 tile_origin_x=cell, tile_origin_y=0)

        assert t0[0, 0, 0] == 255   # ref → red
        assert t1[0, 0, 2] == 255   # mov → blue


# ---------------------------------------------------------------------------
# compute_jacobian_map
# ---------------------------------------------------------------------------

class TestComputeJacobianMap:

    def test_returns_none_for_none_input(self):
        """Stub behaviour: None input → None output."""
        assert compute_jacobian_map(None) is None

    def test_identity_dvf_jacobian_is_one(self):
        """Zero displacement (identity) → Jacobian determinant = 1 everywhere."""
        dvf = np.zeros((32, 32, 2), dtype=np.float32)
        jac = compute_jacobian_map(dvf)
        assert jac is not None
        assert jac.shape == (32, 32)
        np.testing.assert_allclose(jac, 1.0, atol=1e-5)

    def test_invalid_shape_raises(self):
        """Non H×W×2 arrays must raise ValueError."""
        with pytest.raises(ValueError):
            compute_jacobian_map(np.zeros((32, 32, 3)))
        with pytest.raises(ValueError):
            compute_jacobian_map(np.zeros((32, 32)))

    def test_uniform_stretch_jacobian(self):
        """A uniform 2× stretch in x → Jacobian = 2 (det [[2,0],[0,1]])."""
        h, w = 64, 64
        xs = np.arange(w, dtype=np.float32)
        # u_x = x (so phi_x = 2x → ∂u_x/∂x = 1 → det = (1+1)(1+0) = 2)
        ux = np.tile(xs, (h, 1))
        uy = np.zeros((h, w), dtype=np.float32)
        dvf = np.stack([ux, uy], axis=2)
        jac = compute_jacobian_map(dvf)
        assert jac is not None
        # Gradient of linspace-like array is ~1 (central differences)
        # Jacobian = (1+1)*(1+0) - 0*0 = 2
        # Interior values (away from boundary edge effects) should be ≈ 2
        np.testing.assert_allclose(jac[1:-1, 1:-1], 2.0, atol=0.1)

    def test_spacing_px_respects_sample_spacing(self):
        """Jacobian must be invariant to the DVF sampling step when spacing is passed."""
        h, w = 64, 64
        step_px = 4.0
        xs = np.arange(w, dtype=np.float32) * step_px
        ux = np.tile(xs, (h, 1))
        uy = np.zeros((h, w), dtype=np.float32)
        dvf = np.stack([ux, uy], axis=2)
        jac = compute_jacobian_map(dvf, spacing_px=step_px)
        assert jac is not None
        np.testing.assert_allclose(jac[1:-1, 1:-1], 2.0, atol=0.1)

    def test_translation_tps_has_unit_jacobian_in_any_region(self):
        """A pure translation TPS must keep Jacobian determinant at 1 in any ROI."""
        src = np.array(
            [[100.0, 100.0], [300.0, 100.0], [100.0, 300.0], [300.0, 300.0]],
            dtype=np.float64,
        )
        dst = src + np.array([40.0, -25.0], dtype=np.float64)
        wf = TPSWarpField(src_pts=src, dst_pts=dst)

        dvf_a = wf.compute_dense_dvf_region(0, 0, 256, 256, step_px=8)
        dvf_b = wf.compute_dense_dvf_region(1024, 2048, 256, 256, step_px=8)
        jac_a = compute_jacobian_map(dvf_a, spacing_px=8)
        jac_b = compute_jacobian_map(dvf_b, spacing_px=8)

        assert jac_a is not None
        assert jac_b is not None
        np.testing.assert_allclose(jac_a[1:-1, 1:-1], 1.0, atol=0.02)
        np.testing.assert_allclose(jac_b[1:-1, 1:-1], 1.0, atol=0.02)


class TestComputeTpsJacobianStats:

    def test_translation_tps_is_roi_invariant(self):
        src_a = np.array(
            [[100.0, 100.0], [300.0, 100.0], [100.0, 300.0], [300.0, 300.0]],
            dtype=np.float64,
        )
        src_b = src_a + np.array([1200.0, 800.0], dtype=np.float64)
        shift = np.array([40.0, -25.0], dtype=np.float64)
        wf_a = TPSWarpField(src_pts=src_a, dst_pts=src_a + shift)
        wf_b = TPSWarpField(src_pts=src_b, dst_pts=src_b + shift)

        stats_a = compute_tps_jacobian_stats(wf_a, ref_width=4096, ref_height=4096)
        stats_b = compute_tps_jacobian_stats(wf_b, ref_width=4096, ref_height=4096)

        assert stats_a is not None
        assert stats_b is not None
        assert stats_a["n_fold"] == 0
        assert stats_b["n_fold"] == 0
        np.testing.assert_allclose(stats_a["mean_j"], 1.0, atol=0.02)
        np.testing.assert_allclose(stats_b["mean_j"], 1.0, atol=0.02)
        np.testing.assert_allclose(stats_a["min_j"], stats_b["min_j"], atol=0.02)
        np.testing.assert_allclose(stats_a["max_j"], stats_b["max_j"], atol=0.02)

    def test_reference_bounds_clip_landmark_roi(self):
        src = np.array(
            [[900.0, 900.0], [1100.0, 900.0], [900.0, 1100.0], [1100.0, 1100.0]],
            dtype=np.float64,
        )
        dst = src + np.array([20.0, 10.0], dtype=np.float64)
        wf = TPSWarpField(src_pts=src, dst_pts=dst)

        stats = compute_tps_jacobian_stats(wf, ref_width=1024, ref_height=1024)

        assert stats is not None
        assert 0 <= stats["roi_origin_x"] < 1024
        assert 0 <= stats["roi_origin_y"] < 1024
        assert 1 <= stats["roi_width"] <= 1024 - stats["roi_origin_x"]
        assert 1 <= stats["roi_height"] <= 1024 - stats["roi_origin_y"]
        assert stats["roi_step_px"] >= 1


class TestJacobianColormap:

    def test_near_rigid_jacobian_maps_to_visible_neutral_gray(self):
        jmap = np.ones((8, 8), dtype=np.float32)
        rgb = jacobian_to_colormap(jmap)

        assert rgb.shape == (8, 8, 3)
        assert rgb.dtype == np.uint8
        np.testing.assert_array_equal(rgb[0, 0], np.array([232, 232, 232], dtype=np.uint8))

    def test_fold_pixels_map_to_black(self):
        jmap = np.array([[1.0, -0.2]], dtype=np.float32)
        rgb = jacobian_to_colormap(jmap)

        np.testing.assert_array_equal(rgb[0, 1], np.array([0, 0, 0], dtype=np.uint8))


    def test_dynamic_colormap_uses_actual_min_max_range(self):
        jmap = np.array([[0.99, 1.00, 1.01]], dtype=np.float32)
        rgb = jacobian_to_colormap(jmap)

        np.testing.assert_array_equal(rgb[0, 1], np.array([232, 232, 232], dtype=np.uint8))
        assert not np.array_equal(rgb[0, 0], np.array([232, 232, 232], dtype=np.uint8))
        assert not np.array_equal(rgb[0, 2], np.array([232, 232, 232], dtype=np.uint8))

    def test_build_jacobian_overlay_preserves_tissue_and_marks_significant_region(self):
        base = _gray_rgb(16, 16, 180)
        jmap = np.ones((16, 16), dtype=np.float32)
        jmap[4:12, 4:12] = 0.97

        rendered = build_jacobian_overlay(base, jmap, significance_threshold=0.01)

        np.testing.assert_array_equal(rendered[0, 0], np.array([180, 180, 180], dtype=np.uint8))
        assert not np.array_equal(rendered[8, 8], np.array([180, 180, 180], dtype=np.uint8))
        assert np.any(np.all(rendered == np.array([255, 214, 10], dtype=np.uint8), axis=2))

    def test_describe_jacobian_stats_reports_mild_local_compression(self):
        summary = describe_jacobian_stats({
            "has_folds": False,
            "min_j": 0.9798,
            "max_j": 1.0038,
            "max_abs_dev": 0.0202,
            "significance_threshold": 0.01,
        })

        assert summary == "Near-rigid warp; only mild local compression detected."
