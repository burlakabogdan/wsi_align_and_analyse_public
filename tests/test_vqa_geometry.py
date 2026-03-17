from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QTransform

from wsi_align_and_analyse.viewer.overlay_tile_item import OverlayTileItem
from wsi_align_and_analyse.viewer.slide_viewer import SlideViewer
from wsi_align_and_analyse.viewer.tile_item import TileItem
from wsi_align_and_analyse.viewer.view_mode import ViewMode


class _DummyMetadata:
    def __init__(self, width: int = 512, height: int = 512) -> None:
        self.width = width
        self.height = height
        self.level_downsamples = [1.0]
        self.format_type = "svs"


class _DummyImporter:
    def __init__(self, width: int = 512, height: int = 512) -> None:
        self.metadata = _DummyMetadata(width, height)
        self.level_count = 1

    def read_region(self, location, level, size):
        return np.full((size[1], size[0], 3), 255, dtype=np.uint8)


def _matrix_tuple(transform: QTransform) -> tuple[float, float, float, float, float, float]:
    return (
        transform.m11(),
        transform.m12(),
        transform.m21(),
        transform.m22(),
        transform.dx(),
        transform.dy(),
    )


def _assert_transform_close(lhs: QTransform, rhs: QTransform, atol: float = 1e-5) -> None:
    np.testing.assert_allclose(_matrix_tuple(lhs), _matrix_tuple(rhs), atol=atol)


def _make_transform(rotation_deg: float, sx: float = 1.0, sy: float = 1.0) -> QTransform:
    transform = QTransform()
    transform.rotate(rotation_deg)
    transform.scale(sx, sy)
    return transform


def _make_viewer(qtbot, monkeypatch: pytest.MonkeyPatch) -> tuple[SlideViewer, TileItem, TileItem]:
    monkeypatch.setattr(OverlayTileItem, "prefetch_visible", lambda self, rect: None)

    viewer = SlideViewer()
    viewer.resize(640, 480)
    qtbot.addWidget(viewer)

    ref = TileItem(_DummyImporter(), viewer._tile_cache, (512, 512), slide_id=1, level=0, has_background=True)
    mov = TileItem(_DummyImporter(), viewer._tile_cache, (512, 512), slide_id=2, level=0, has_background=True)
    viewer._scene.addItem(ref)
    viewer._scene.addItem(mov)
    viewer._slides = {1: ref, 2: mov}

    ref.setPos(120.0, 80.0)
    ref.setTransform(_make_transform(11.0, 1.03, 0.98))
    mov.setPos(240.0, 150.0)
    mov.setTransform(_make_transform(-7.0, 0.97, 1.02))

    viewer._arrange_slides()
    qtbot.wait(1)
    return viewer, ref, mov


def _apply_affine(M: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    vec = np.array([point[0], point[1], 1.0], dtype=np.float64)
    return M @ vec


def test_overlay_item_uses_same_scene_transform_as_reference_slide(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    viewer, ref, mov = _make_viewer(qtbot, monkeypatch)

    viewer.set_view_mode(ViewMode.OVERLAY)
    overlay = viewer._overlay_item

    assert overlay is not None
    _assert_transform_close(overlay.sceneTransform(), ref.sceneTransform())
    _assert_transform_close(
        overlay.get_mov_transform(),
        viewer._relative_transform_ref_local_to_mov_local(ref, mov),
    )


def test_overlay_sampling_matrix_matches_ref_local_to_mov_local_mapping(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer, ref, mov = _make_viewer(qtbot, monkeypatch)

    viewer.set_view_mode(ViewMode.OVERLAY)
    overlay = viewer._overlay_item

    assert overlay is not None
    assert overlay._rel_M is not None

    t_ref = viewer._scene_transform(ref)
    t_mov = viewer._scene_transform(mov)
    t_mov_inv, ok = t_mov.inverted()
    assert ok
    expected = t_mov_inv * t_ref
    expected_M = np.array(
        [
            [expected.m11(), expected.m21(), expected.dx()],
            [expected.m12(), expected.m22(), expected.dy()],
        ],
        dtype=np.float64,
    )

    np.testing.assert_allclose(overlay._rel_M, expected_M, atol=1e-5)

    sample_ref = (140.0, 110.0)
    np.testing.assert_allclose(
        _apply_affine(overlay._rel_M, sample_ref),
        _apply_affine(expected_M, sample_ref),
        atol=1e-5,
    )


def test_switching_between_normal_and_overlay_preserves_view_transform(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    viewer, _, _ = _make_viewer(qtbot, monkeypatch)

    viewer.scale(1.4, 1.4)
    viewer.centerOn(QPointF(260.0, 220.0))
    before = viewer._capture_view_state()

    viewer.set_view_mode(ViewMode.OVERLAY)
    after_overlay = viewer._capture_view_state()
    _assert_transform_close(after_overlay["transform"], before["transform"])
    np.testing.assert_allclose(
        (after_overlay["center_scene"].x(), after_overlay["center_scene"].y()),
        (before["center_scene"].x(), before["center_scene"].y()),
        atol=1e-3,
    )

    viewer.set_view_mode(ViewMode.NORMAL)
    after_normal = viewer._capture_view_state()
    _assert_transform_close(after_normal["transform"], before["transform"])
    np.testing.assert_allclose(
        (after_normal["center_scene"].x(), after_normal["center_scene"].y()),
        (before["center_scene"].x(), before["center_scene"].y()),
        atol=1e-3,
    )


def test_overlay_geometry_tracks_runtime_slide_position_and_transform_updates(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer, ref, mov = _make_viewer(qtbot, monkeypatch)

    viewer.set_view_mode(ViewMode.OVERLAY)
    overlay = viewer._overlay_item
    assert overlay is not None

    viewer.set_slide_position(1, 180.0, 95.0)
    _assert_transform_close(overlay.sceneTransform(), ref.sceneTransform())

    ref_transform = _make_transform(18.0, 1.01, 0.96)
    viewer.set_slide_transform(
        1,
        ref_transform.m11(),
        ref_transform.m21(),
        ref_transform.dx(),
        ref_transform.m12(),
        ref_transform.m22(),
        ref_transform.dy(),
    )
    _assert_transform_close(overlay.sceneTransform(), ref.sceneTransform())

    mov_transform = _make_transform(-13.0, 0.99, 1.04)
    viewer.set_slide_transform(
        2,
        mov_transform.m11(),
        mov_transform.m21(),
        mov_transform.dx(),
        mov_transform.m12(),
        mov_transform.m22(),
        mov_transform.dy(),
    )
    _assert_transform_close(
        overlay.get_mov_transform(),
        viewer._relative_transform_ref_local_to_mov_local(ref, mov),
    )
