from __future__ import annotations

from PyQt6.QtGui import QImage

from wsi_align_and_analyse.viewer.tile_cache import TileCache
from wsi_align_and_analyse.viewer.tile_item import TileItem
from wsi_align_and_analyse.wsi.metadata import WSIMetadata


class _ImporterStub:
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
        self.preview_thumbnail = None


def test_on_tile_ready_keeps_worker_cached_qimage_representation(qapp) -> None:
    cache = TileCache()
    tile = TileItem(_ImporterStub(), cache, (512, 512), slide_id=5)

    img = QImage(32, 32, QImage.Format.Format_RGB888)
    img.fill(0x00A0FF)
    key = (5, 0, 1, 2, 1.0)
    cache.put(key, img)

    tile._on_tile_ready(0, 1, 2, img, 1.0)

    cached = cache.get(key)
    assert isinstance(cached, QImage)
    assert cached is img


def test_gamma_fallback_cache_promotes_exact_match_as_qimage(qapp) -> None:
    cache = TileCache()
    tile = TileItem(_ImporterStub(), cache, (512, 512), slide_id=8)

    img = QImage(32, 32, QImage.Format.Format_RGB888)
    img.fill(0x808080)
    source_key = (8, 0, 0, 0, 1.0)
    target_key = (8, 0, 0, 0, 1.5)
    cache.put(source_key, img)

    pix = tile._as_pixmap(img)
    assert pix is not None
    converted = tile._remap_pixmap_gamma(pix, 1.0, 1.5)
    assert converted is not None

    converted_image = tile._as_qimage(converted)
    assert converted_image is not None
    cache.put(target_key, converted_image)

    cached = cache.get(target_key)
    assert isinstance(cached, QImage)
