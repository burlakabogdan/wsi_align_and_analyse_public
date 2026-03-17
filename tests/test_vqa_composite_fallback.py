from __future__ import annotations

import os
import threading

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication

import wsi_align_and_analyse.viewer.overlay_tile_item as overlay_tile_item_module
from wsi_align_and_analyse.viewer.overlay_tile_item import OverlayTileItem, _CompositeWorker
from wsi_align_and_analyse.viewer.tile_cache import TileCache
from wsi_align_and_analyse.viewer.view_mode import ViewMode
from wsi_align_and_analyse.logic.warp_field import TPSWarpField

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _DummyMetadata:
    def __init__(self, width: int = 1024, height: int = 1024) -> None:
        self.width = width
        self.height = height
        self.level_downsamples = [1.0, 2.0]
        self.format_type = "svs"


class _DummyImporter:
    def __init__(self, width: int = 1024, height: int = 1024) -> None:
        self.metadata = _DummyMetadata(width, height)
        self.level_count = 2

    def read_region(self, location, level, size):
        return np.full((size[1], size[0], 3), 200, dtype=np.uint8)


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_image(value: int, size: int = 256) -> QImage:
    arr = np.full((size, size, 3), value, dtype=np.uint8)
    return QImage(arr.tobytes(), size, size, 3 * size, QImage.Format.Format_RGB888).copy()


def _make_overlay(mode: ViewMode = ViewMode.OVERLAY) -> OverlayTileItem:
    _ensure_app()
    return OverlayTileItem(
        _DummyImporter(),
        _DummyImporter(),
        slide_id_ref=1,
        slide_id_mov=2,
        raw_cache=TileCache(max_tiles=128),
        composite_cache=TileCache(max_tiles=128),
        slide_dims=(1024, 1024),
        mode=mode,
        level=0,
    )


def test_try_submit_composite_uses_cached_moving_tile_for_identity_overlay(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)
    started = []
    overlay._thread_pool = type("_Pool", (), {"start": lambda self, worker: started.append(worker)})()

    try:
        overlay._cache.put(overlay._cache_key(ref=True, level=0, tx=0, ty=0), _make_image(180))
        overlay._cache.put(overlay._cache_key(ref=False, level=0, tx=0, ty=0), _make_image(120))
        overlay._try_submit_composite(0, 0, 0)

        assert len(started) == 1
    finally:
        overlay.shutdown()


def test_prefetch_visible_requests_one_tile_margin_ring(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)
    loader_calls: list[tuple[bool, list[tuple[int, int, int]]]] = []

    try:
        monkeypatch.setattr(overlay, "_try_submit_composite", lambda level, tx, ty: None)
        monkeypatch.setattr(
            overlay,
            "_start_loader",
            lambda requests, *, ref: loader_calls.append((ref, list(requests))),
        )

        overlay.prefetch_visible(QRectF(0, 0, 200, 200))

        ref_requests = [req for ref, reqs in loader_calls if ref for req in reqs]
        mov_requests = [req for ref, reqs in loader_calls if not ref for req in reqs]
        assert (0, 0, 0) in ref_requests
        assert (0, 1, 0) in ref_requests
        assert (0, 0, 1) in ref_requests
        assert (0, 1, 1) in ref_requests
        assert (0, 0, 0) in mov_requests
        assert (0, 1, 0) in mov_requests
        assert (0, 0, 1) in mov_requests
        assert (0, 1, 1) in mov_requests
    finally:
        overlay.shutdown()


def test_load_image_comparison_tile_uses_cached_moving_tile_when_no_warp(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)

    try:
        cached_arr = np.full((32, 32, 3), 170, dtype=np.uint8)
        monkeypatch.setattr(
            overlay,
            "_load_warped_moving_patch",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("warp path should not run")),
        )

        result = overlay._load_image_comparison_tile(
            0,
            0,
            0,
            output_shape=(32, 32),
            affine_matrix=None,
            tps_warp_field=None,
            cached_arr_mov=cached_arr,
        )

        assert np.array_equal(result, cached_arr)
    finally:
        overlay.shutdown()


def test_load_image_comparison_tile_reuses_warped_moving_cache(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)

    try:
        overlay._rel_M = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        calls = []

        def _fake_load(*args, **kwargs):
            calls.append((args, kwargs))
            return np.full((32, 32, 3), 90, dtype=np.uint8)

        monkeypatch.setattr(overlay, "_load_warped_moving_patch", _fake_load)

        result1 = overlay._load_image_comparison_tile(
            0,
            0,
            0,
            output_shape=(32, 32),
            affine_matrix=overlay._rel_M,
            tps_warp_field=None,
            cached_arr_mov=None,
        )
        result2 = overlay._load_image_comparison_tile(
            0,
            0,
            0,
            output_shape=(32, 32),
            affine_matrix=overlay._rel_M,
            tps_warp_field=None,
            cached_arr_mov=None,
        )

        assert len(calls) == 1
        assert np.array_equal(result1, result2)
    finally:
        overlay.shutdown()


def test_try_submit_composite_reuses_cached_raw_arrays(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)
    started = []
    overlay._thread_pool = type("_Pool", (), {"start": lambda self, worker: started.append(worker)})()

    try:
        ref_img = _make_image(180)
        mov_img = _make_image(120)
        ref_key = overlay._cache_key(ref=True, level=0, tx=0, ty=0)
        mov_key = overlay._cache_key(ref=False, level=0, tx=0, ty=0)
        overlay._cache.put(ref_key, ref_img)
        overlay._cache.put(mov_key, mov_img)

        arr_ref = np.full((256, 256, 3), 180, dtype=np.uint8)
        arr_mov = np.full((256, 256, 3), 120, dtype=np.uint8)
        overlay._raw_array_cache.put(ref_key, arr_ref)  # type: ignore[arg-type]
        overlay._raw_array_cache.put(mov_key, arr_mov)  # type: ignore[arg-type]

        monkeypatch.setattr(
            overlay,
            "_pixmap_to_array",
            lambda _pix: (_ for _ in ()).throw(AssertionError("raw tile conversion should not run")),
        )

        overlay._try_submit_composite(0, 0, 0)

        assert len(started) == 1
        worker = started[0]
        assert worker._arr_ref is arr_ref
        assert worker._arr_mov is arr_mov
    finally:
        overlay.shutdown()


def test_warped_moving_cache_invalidates_after_transform_change(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)

    try:
        overlay._rel_M = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        monkeypatch.setattr(overlay, "_prefetch_from_views", lambda: None)
        monkeypatch.setattr(overlay, "update", lambda *args, **kwargs: None)
        monkeypatch.setattr(overlay, "_cancel_batched_update", lambda: None)
        calls = []

        def _fake_load(*args, **kwargs):
            calls.append((args, kwargs))
            return np.full((32, 32, 3), 90 + len(calls), dtype=np.uint8)

        monkeypatch.setattr(overlay, "_load_warped_moving_patch", _fake_load)

        overlay._load_image_comparison_tile(
            0,
            0,
            0,
            output_shape=(32, 32),
            affine_matrix=overlay._rel_M,
            tps_warp_field=None,
            cached_arr_mov=None,
        )

        overlay.set_mov_translate(5.0, 0.0)

        overlay._load_image_comparison_tile(
            0,
            0,
            0,
            output_shape=(32, 32),
            affine_matrix=overlay._rel_M,
            tps_warp_field=None,
            cached_arr_mov=None,
        )

        assert len(calls) == 2
    finally:
        overlay.shutdown()


class _FakePixmap:
    def __init__(self, width: int, height: int) -> None:
        self._width = width
        self._height = height

    def width(self) -> int:
        return self._width

    def height(self) -> int:
        return self._height

    def copy(self, x: int, y: int, width: int, height: int):
        return _FakePixmap(width, height)


def test_reference_tile_fallback_uses_coarser_raw_tile_when_current_tile_missing(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)

    try:
        monkeypatch.setattr(
            overlay,
            "_lookup_cached_raw_tile",
            lambda *, ref, level, tx, ty: object() if ref and level == 1 and tx == 0 and ty == 0 else None,
        )
        monkeypatch.setattr(
            overlay,
            "_cache_tile_to_pixmap",
            lambda pix: _FakePixmap(256, 256) if pix is not None else None,
        )

        fallback = overlay._get_reference_tile_fallback(0, 1, 0)

        assert fallback is not None
        assert fallback.width() > 0
        assert fallback.height() > 0
    finally:
        overlay.shutdown()


class _DeletedSignal:
    def emit(self, *args, **kwargs) -> None:
        raise RuntimeError("wrapped C/C++ object of type OverlayTileItem has been deleted")


class _DeletedOverlayStub:
    def __init__(self) -> None:
        self._mode = ViewMode.OVERLAY
        self._opacity_ref = 1.0
        self._opacity_mov = 1.0
        self._cell_size = 256
        self._deform_grid_spacing = 256
        self._grid_offset_x = 0
        self._grid_offset_y = 0
        self._deform_grid_deformed = False
        self._deform_warp_field = None
        self._tps_warp_field = None
        self._warp_token = 0
        self._rel_M = None
        self._tile_size = 256
        self._disposed = False
        self.composite_ready = _DeletedSignal()
        self._composite_lock = threading.Lock()
        self._pending_composites = {(0, 0, 0)}

    def _uses_patch_based_moving(self, mode) -> bool:
        return True

    def _load_warped_moving_patch(self, level, tx, ty, output_shape, *, affine_matrix=None, tps_warp_field=None):
        h, w = output_shape
        return np.zeros((h, w, 3), dtype=np.uint8)


def test_composite_worker_swallows_deleted_overlay_runtime_error(caplog) -> None:
    item = _DeletedOverlayStub()
    worker = _CompositeWorker(
        item,
        level=0,
        tx=0,
        ty=0,
        arr_ref=np.zeros((32, 32, 3), dtype=np.uint8),
        arr_mov=None,
    )

    worker.run()

    assert item._pending_composites == set()
    assert "OverlayTileItem has been deleted" not in caplog.text


def test_opacity_change_invalidates_pending_composites_and_stale_results(monkeypatch) -> None:
    overlay = _make_overlay(ViewMode.OVERLAY)

    try:
        prefetch_calls: list[None] = []
        monkeypatch.setattr(overlay, "_prefetch_from_views", lambda: prefetch_calls.append(None))

        overlay._pending_composites = {(0, 0, 0)}
        old_token = overlay._warp_token

        overlay.set_opacity_ref(0.5)

        assert overlay._warp_token == old_token + 1
        assert overlay._pending_composites == set()
        assert len(prefetch_calls) == 1

        overlay._on_composite_ready(
            0,
            0,
            0,
            bytes([0, 0, 0] * 4),
            2,
            2,
            ViewMode.OVERLAY.value,
            overlay._cell_size,
            False,
            old_token,
        )

        assert overlay._composite_cache.get(overlay._composite_cache_key(0, 0, 0)) is None
    finally:
        overlay.shutdown()


def test_jacobian_mode_builds_heatmap_tile_instead_of_checkerboard() -> None:
    overlay = _make_overlay(ViewMode.JACOBIAN)

    try:
        src = np.array(
            [[0.0, 0.0], [128.0, 0.0], [0.0, 128.0], [128.0, 128.0]],
            dtype=np.float64,
        )
        dst = src + np.array([24.0, -12.0], dtype=np.float64)
        warp = TPSWarpField(src_pts=src, dst_pts=dst)

        base_tile = np.full((64, 64, 3), 200, dtype=np.uint8)
        tile = overlay._build_jacobian_tile(
            level=0,
            tx=0,
            ty=0,
            output_shape=(64, 64),
            warp_field=warp,
            base_tile=base_tile,
        )

        assert tile.shape == (64, 64, 3)
        assert tile.dtype == np.uint8
        np.testing.assert_array_equal(tile[8, 8], np.array([200, 200, 200], dtype=np.uint8))
        np.testing.assert_array_equal(tile[32, 32], np.array([200, 200, 200], dtype=np.uint8))
    finally:
        overlay.shutdown()


def test_flashlight_mode_uses_warped_moving_tile_not_checkerboard(monkeypatch) -> None:
    checkerboard_called = False
    moving_tile = np.full((32, 32, 3), 77, dtype=np.uint8)
    emitted: list[tuple] = []

    class _Signal:
        def emit(self, *args) -> None:
            emitted.append(args)

    class _FlashlightStub:
        def __init__(self) -> None:
            self._mode = ViewMode.FLASHLIGHT
            self._opacity_ref = 1.0
            self._opacity_mov = 1.0
            self._cell_size = 256
            self._deform_grid_spacing = 256
            self._grid_offset_x = 123
            self._grid_offset_y = 456
            self._deform_grid_deformed = False
            self._deform_warp_field = None
            self._tps_warp_field = None
            self._warp_token = 0
            self._rel_M = None
            self._tile_size = 256
            self._disposed = False
            self.composite_ready = _Signal()
            self._composite_lock = threading.Lock()
            self._pending_composites = {(0, 0, 0)}

        def _load_image_comparison_tile(self, *args, **kwargs):
            return moving_tile

    def _fake_checkerboard(*args, **kwargs):
        nonlocal checkerboard_called
        checkerboard_called = True
        return np.full((32, 32, 3), 255, dtype=np.uint8)

    monkeypatch.setattr(overlay_tile_item_module, "build_checkerboard", _fake_checkerboard)

    item = _FlashlightStub()
    worker = _CompositeWorker(
        item,
        level=0,
        tx=0,
        ty=0,
        arr_ref=np.full((32, 32, 3), 10, dtype=np.uint8),
        arr_mov=None,
    )

    worker.run()

    assert checkerboard_called is False
    assert item._pending_composites == set()
    assert len(emitted) == 1
    rgb_bytes = emitted[0][3]
    rendered = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(32, 32, 3)
    np.testing.assert_array_equal(rendered[0, 0], np.array([77, 77, 77], dtype=np.uint8))
    np.testing.assert_array_equal(rendered[15, 15], np.array([77, 77, 77], dtype=np.uint8))
