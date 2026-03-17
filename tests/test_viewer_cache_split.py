from __future__ import annotations

import numpy as np

from wsi_align_and_analyse.viewer.slide_viewer import SlideViewer
from wsi_align_and_analyse.viewer.tile_cache import TileCache
from wsi_align_and_analyse.viewer.tile_item import TileItem
from wsi_align_and_analyse.wsi.metadata import WSIMetadata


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
        self.preview_thumbnail = np.full((16, 24, 3), 120, dtype=np.uint8)


def test_slide_viewer_uses_distinct_raw_preview_and_overlay_caches(qapp) -> None:
    viewer = SlideViewer()
    try:
        assert viewer._raw_tile_cache is viewer._tile_cache
        assert viewer._preview_cache is not viewer._raw_tile_cache
        assert viewer._overlay_composite_cache is not viewer._raw_tile_cache
        assert viewer._overlay_composite_cache is not viewer._preview_cache
    finally:
        viewer.deleteLater()


def test_tile_item_stores_preview_in_preview_cache_only(qapp) -> None:
    raw_cache = TileCache(max_tiles=8)
    preview_cache = TileCache(max_tiles=8)
    slide_id = 11

    tile = TileItem(
        _ImporterWithPreview(),
        raw_cache,
        (512, 512),
        preview_cache=preview_cache,
        slide_id=slide_id,
    )

    preview_key = (slide_id, -1, 0, 0, 1.0)
    assert preview_cache.get(preview_key) is not None
    assert raw_cache.get(preview_key) is None
    assert tile._preview_pixmap is not None
