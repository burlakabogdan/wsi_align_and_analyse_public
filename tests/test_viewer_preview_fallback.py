from __future__ import annotations

import numpy as np

from wsi_align_and_analyse.viewer.tile_cache import TileCache
from wsi_align_and_analyse.viewer.tile_item import TileItem
from wsi_align_and_analyse.wsi.metadata import WSIMetadata
from wsi_align_and_analyse.wsi.wsi_loader import WsiLoaderWorker


class _ImporterWithPreview:
    def __init__(self) -> None:
        self.metadata = WSIMetadata(
            width=512,
            height=512,
            pixel_size_x=0.25,
            pixel_size_y=0.25,
            level_downsamples=[1.0],
            format_type="vsi",
        )
        self.level_count = 1
        self.preview_thumbnail = np.full((32, 48, 3), 180, dtype=np.uint8)


class _PainterStub:
    def __init__(self) -> None:
        self.calls = []

    def drawPixmap(self, dest, pixmap, src) -> None:
        self.calls.append((dest, pixmap, src))


class _WorkerImporterStub:
    def __init__(self, _path: str) -> None:
        self.metadata = WSIMetadata(
            width=1024,
            height=768,
            pixel_size_x=0.25,
            pixel_size_y=0.25,
            level_downsamples=[1.0, 4.0],
            format_type="vsi",
        )
        self.preview_thumbnail = None
        self.open_calls = 0

    def open(self) -> None:
        self.open_calls += 1

    def get_thumbnail(self, *, max_size: int = 2048):
        return np.full((24, 24, 3), min(max_size, 255), dtype=np.uint8)


def test_tile_item_builds_preview_pixmap_and_draws_it(qapp) -> None:
    tile = TileItem(_ImporterWithPreview(), TileCache(), (512, 512), slide_id=1, has_background=True)

    assert tile._preview_pixmap is not None
    assert tile._preview_pixmap.width() == 48
    assert tile._preview_pixmap.height() == 32

    painter = _PainterStub()
    tile._draw_preview_background(painter)

    assert len(painter.calls) == 1


def test_wsi_loader_populates_importer_preview_thumbnail(monkeypatch) -> None:
    captured = []

    monkeypatch.setattr("wsi_align_and_analyse.wsi.wsi_loader.WSIImporter", _WorkerImporterStub)

    worker = WsiLoaderWorker("fake.vsi")
    worker.signals.slide_loaded.connect(lambda importer, dimensions, file_path: captured.append((importer, dimensions, file_path)))

    worker.run()

    assert len(captured) == 1
    importer, dimensions, file_path = captured[0]
    assert dimensions == (1024, 768)
    assert file_path == "fake.vsi"
    assert importer.preview_thumbnail is not None
    assert importer.preview_thumbnail.shape == (24, 24, 3)
