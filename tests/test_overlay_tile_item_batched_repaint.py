from __future__ import annotations

from PyQt6.QtCore import QRectF

from wsi_align_and_analyse.viewer.overlay_tile_item import OverlayTileItem


class _TimerStub:
    def __init__(self) -> None:
        self.active = False
        self.start_calls = []
        self.stop_calls = 0

    def isActive(self) -> bool:
        return self.active

    def start(self, interval_ms: int) -> None:
        self.active = True
        self.start_calls.append(interval_ms)

    def stop(self) -> None:
        self.active = False
        self.stop_calls += 1


class _OverlayBatchStub:
    _queue_batched_update = OverlayTileItem._queue_batched_update
    _flush_pending_update = OverlayTileItem._flush_pending_update
    _cancel_batched_update = OverlayTileItem._cancel_batched_update

    def __init__(self, timer) -> None:
        self._batched_update_timer = timer
        self._pending_update_rect = None
        self._batched_update_interval_ms = 16
        self._disposed = False
        self.updated_rects = []

    def update(self, rect=None) -> None:
        self.updated_rects.append(rect)


def test_overlay_queue_batched_update_merges_rects() -> None:
    timer = _TimerStub()
    item = _OverlayBatchStub(timer)

    item._queue_batched_update(QRectF(10.0, 20.0, 30.0, 40.0))
    item._queue_batched_update(QRectF(25.0, 35.0, 10.0, 15.0))

    assert item.updated_rects == []
    assert timer.start_calls == [16]
    assert item._pending_update_rect == QRectF(10.0, 20.0, 30.0, 40.0)

    item._flush_pending_update()

    assert item.updated_rects == [QRectF(10.0, 20.0, 30.0, 40.0)]
    assert item._pending_update_rect is None


def test_overlay_cancel_batched_update_stops_timer() -> None:
    timer = _TimerStub()
    item = _OverlayBatchStub(timer)

    item._queue_batched_update(QRectF(1.0, 1.0, 5.0, 5.0))
    item._cancel_batched_update()

    assert timer.stop_calls == 1
    assert item._pending_update_rect is None
    assert item.updated_rects == []


def test_overlay_queue_batched_update_ignores_when_disposed() -> None:
    timer = _TimerStub()
    item = _OverlayBatchStub(timer)
    item._disposed = True

    item._queue_batched_update(QRectF(0.0, 0.0, 10.0, 10.0))

    assert item.updated_rects == []
    assert item._pending_update_rect is None
    assert timer.start_calls == []
