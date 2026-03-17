"""ThumbnailLoader – centralised, cached thumbnail extraction.

This utility belongs to *logic* layer and should be used instead of direct
`WSIImporter.get_thumbnail()` calls so that thumbnail sizing is driven by
configuration and thumbnails are reused across the application.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Tuple, Union

import numpy as np

from .config_loader import get_config
from ..wsi.importer import WSIImporter

# Enum of size keys
SizeKey = Union[Literal["low", "high", "retry", "orig"], int]


class ThumbnailLoader:
    """Provide cached thumbnail images for WSIs.

    Thumbnails are cached in memory (LRU) keyed by *(path, size_px)*. This
    avoids re-decoding the same slide multiple times in a session.
    """

    # ------------------------------------------------------------------
    # Public API (static helpers) – no need to instantiate the class.
    # ------------------------------------------------------------------

    @staticmethod
    def get(path: str | Path, *, size: SizeKey = "low") -> np.ndarray:
        """Return RGB thumbnail at requested predefined size.

        Parameters
        ----------
        path : str | Path
            Slide file on disk.
        size : {'low', 'high', 'retry', 'orig'} | int
            Which resolution to load as defined in *config.yaml*::
                low   -> thumbnail.max_side_thumb
                high  -> thumbnail.hi_res_thumb
                retry -> thumbnail.max_side_retry
                orig  -> original size (no downscale)
                int   -> max side in pixels
        """
        cfg = get_config().thumbnail
        max_px: int | None
        if size == "orig":
            # Use a very large sentinel so importer selects level 0 without TypeError
            max_px = 1_000_000  # effectively "no downscale"
        elif size == "low":
            max_px = cfg.max_side_thumb
        elif size == "high":
            max_px = cfg.hi_res_thumb
        elif size == "retry":
            max_px = cfg.max_side_retry
        elif isinstance(size, int):
            max_px = int(size)
        else:  # pragma: no cover – mypy/typing guarantee
            raise ValueError(f"Unknown thumbnail size key: {size}")

        return _load_thumbnail_cached(Path(path).resolve(), max_px)


# ----------------------------------------------------------------------
# Internal helpers (cached)
# ----------------------------------------------------------------------


@lru_cache(maxsize=64)
def _load_thumbnail_cached(path: Path, max_px: int | None) -> np.ndarray:  # noqa: D401
    """Load thumbnail and cache by *path* and *max_px*.

    The cache size of 64 is empirical – adjust if memory pressure arises.
    """
    importer = WSIImporter(path)
    return importer.get_thumbnail(max_size=max_px)
