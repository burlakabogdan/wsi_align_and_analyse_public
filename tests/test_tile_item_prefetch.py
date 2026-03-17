from __future__ import annotations

from PyQt6.QtCore import QRect, QRectF

from wsi_align_and_analyse.viewer.tile_item import TileItem


class _CacheStub:
    def __init__(self) -> None:
        self._items = {}

    def get(self, key):
        return self._items.get(key)

    def put(self, key, value) -> None:
        self._items[key] = value


class _MetadataStub:
    def __init__(self) -> None:
        self.level_downsamples = [1.0]
        self.format_type = "vsi"


class _ImporterStub:
    def __init__(self) -> None:
        self.metadata = _MetadataStub()
        self.level_count = 1


class _MappedSceneRect:
    def __init__(self, rect: QRectF) -> None:
        self._rect = rect

    def boundingRect(self) -> QRectF:
        return QRectF(self._rect)


class _ViewportStub:
    def __init__(self, rect: QRect) -> None:
        self._rect = QRect(rect)

    def rect(self) -> QRect:
        return QRect(self._rect)


class _ViewStub:
    def __init__(self, rect: QRectF) -> None:
        self._scene_rect = QRectF(rect)
        self._viewport = _ViewportStub(QRect(0, 0, int(rect.width()), int(rect.height())))

    def viewport(self):
        return self._viewport

    def mapToScene(self, _rect: QRect) -> _MappedSceneRect:
        return _MappedSceneRect(self._scene_rect)


class _SceneStub:
    def __init__(self, rect: QRectF) -> None:
        self._view = _ViewStub(rect)

    def views(self):
        return [self._view]


class _TilePrefetchStub:
    _quantize_gamma = TileItem._quantize_gamma
    _prefetch_from_views = TileItem._prefetch_from_views
    prefetch_initial_level = TileItem.prefetch_initial_level
    prefetch_visible = TileItem.prefetch_visible

    def __init__(self) -> None:
        self._tile_size = 256
        self._level = 0
        self._slide_id = 7
        self._gamma = 1.0
        self._cache = _CacheStub()
        self._importer = _ImporterStub()
        self.requested_rects: list[QRectF] = []
        self.loader_requests: list[list[tuple[int, int, int]]] = []
        self._scene = _SceneStub(QRectF(100.0, 150.0, 320.0, 200.0))

    def scene(self):
        return self._scene

    def mapFromScene(self, rect: QRectF):
        return _MappedSceneRect(rect)

    def boundingRect(self) -> QRectF:
        return QRectF(0.0, 0.0, 4096.0, 4096.0)

    def _tiles_in_rect(self, rect: QRectF):
        self.requested_rects.append(QRectF(rect))
        return [(0, 1, 1), (0, 2, 1)]

    def _start_loader(self, requests):
        self.loader_requests.append(list(requests))


def test_prefetch_visible_requests_viewport_tiles_with_margin() -> None:
    tile = _TilePrefetchStub()

    TileItem.prefetch_visible(tile, QRectF(100.0, 150.0, 320.0, 200.0), margin_tiles=1)

    assert len(tile.requested_rects) == 1
    rect = tile.requested_rects[0]
    assert rect == QRectF(0.0, 0.0, 676.0, 606.0)
    assert tile.loader_requests == [[(0, 1, 1), (0, 2, 1)]]


def test_prefetch_initial_level_uses_scene_viewport_before_full_bounding_rect() -> None:
    tile = _TilePrefetchStub()

    TileItem.prefetch_initial_level(tile)

    assert len(tile.requested_rects) == 1
    assert tile.requested_rects[0] == QRectF(0.0, 0.0, 676.0, 606.0)
    assert tile.loader_requests == [[(0, 1, 1), (0, 2, 1)]]
