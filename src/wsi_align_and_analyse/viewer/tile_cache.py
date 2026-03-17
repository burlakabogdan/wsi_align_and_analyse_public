from __future__ import annotations

"""Tile caching utilities for the deep-zoom viewer.

This module provides a lightweight **least-recently-used (LRU)** cache for
`QPixmap` tiles produced by the `WSIImporter.read_region` API.  The cache keeps
track of both *tile count* **and** *total memory usage* and will evict the
least-recently-accessed tiles whenever either limit is exceeded.

The implementation deliberately avoids any Qt GUI requirements apart from
`QPixmap`, making it safe to import in head-less contexts (e.g. pytest or
command-line tools).  When Qt is not available or you prefer to unit-test
without a full `QGuiApplication`, you can store *dummy* objects that expose one
of the supported byte-count methods described in
`TileCache._estimate_bytes()`.  This keeps the public API identical between
production and test environments.
"""

from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

try:
    # Only import when available – tests can inject dummy objects instead.
    from PyQt6.QtGui import QPixmap  # type: ignore
except ModuleNotFoundError:  # pragma: no cover – makes mypy/ruff happy
    QPixmap = Any  # type: ignore  # noqa: N816 – allow upper-case alias

__all__ = ["TileCache"]

Key = Tuple[int, int, int, int, float]  # (slide_id, level, x, y, gamma)


class TileCache:
    """LRU cache for deep-zoom *tiles* (usually ``QPixmap`` instances).

    Parameters
    ----------
    max_tiles
        Maximum number of tiles to keep in memory.  When the limit is exceeded
        the least-recently-used tiles are evicted until the count is within
        the threshold.
    max_bytes
        Optional memory budget **in bytes**.  If provided, the cache will also
        ensure that the *estimated* total memory footprint of all tiles does
        not exceed this value.  The estimate is computed via
        :py:meth:`_estimate_bytes`.
    """

    def __init__(self, *, max_tiles: int = 512, max_bytes: Optional[int] = None):
        if max_tiles <= 0:
            raise ValueError("max_tiles must be > 0")
        self.max_tiles = max_tiles
        self.max_bytes = max_bytes if max_bytes and max_bytes > 0 else None

        self._items: "OrderedDict[Key, QPixmap]" = OrderedDict()
        self._current_bytes: int = 0

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def get(self, key: Key) -> Optional[QPixmap]:
        """Return cached pixmap for *key* and mark it as recently used."""
        pix = self._items.get(key)
        if pix is None:
            return None
        # Move to end (MRU) – OrderedDict pop+re-insert.
        self._items.move_to_end(key)  # type: ignore[arg-type]
        return pix

    def put(self, key: Key, pixmap: QPixmap) -> None:
        """Insert *pixmap* into the cache under *key*, evicting as needed."""
        if key in self._items:  # Replace existing – subtract previous size
            old = self._items.pop(key)
            self._current_bytes -= self._estimate_bytes(old)

        size = self._estimate_bytes(pixmap)
        self._items[key] = pixmap  # type: ignore[index]
        self._current_bytes += size

        self._evict_if_needed()

    def clear(self) -> None:
        """Remove all cached tiles."""
        self._items.clear()
        self._current_bytes = 0

    def pop(self, key: Key, default: Any = None) -> Optional[QPixmap]:
        """Remove *key* from the cache and return its value if present."""
        pix = self._items.pop(key, default)
        if pix is default:
            return default
        self._current_bytes -= self._estimate_bytes(pix)
        return pix

    def keys(self):
        """Return a snapshot of cached keys in LRU order."""
        return list(self._items.keys())

    def __len__(self) -> int:  # pragma: no cover – trivial
        return len(self._items)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _evict_if_needed(self) -> None:
        """Evict LRU entries until cache is within configured limits."""
        while True:
            too_many_tiles = len(self._items) > self.max_tiles
            too_many_bytes = (
                self.max_bytes is not None and self._current_bytes > self.max_bytes
            )
            if not (too_many_tiles or too_many_bytes):
                break

            # Popitem(last=False) pops the *least* recently used
            key, pix = self._items.popitem(last=False)
            self._current_bytes -= self._estimate_bytes(pix)
            # Explicitly delete reference – helps GC when not using Qt cache
            del pix  # noqa: PLW0645 – not strictly needed but explicit is better

    # ------------------------------------------------------------------
    # Byte-size estimation – attempts several strategies for robustness
    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_bytes(obj: Any) -> int:
        """Best-effort byte size estimation for *obj*.

        1. If the object exposes a ``sizeInBytes()`` or ``byteCount()`` method,
           use it.
        2. If it has ``width()`` and ``height()`` attributes (e.g. QPixmap or
           QImage), assume 32-bit RGBA and compute ``w * h * 4``.
        3. Fall back to ``0`` (cache will then be governed only by tile count).
        """
        if hasattr(obj, "sizeInBytes") and callable(obj.sizeInBytes):  # Qt ≥ 5.15
            try:
                return int(obj.sizeInBytes())  # type: ignore[arg-type, return-value]
            except Exception:  # pragma: no cover – defensive
                pass
        if hasattr(obj, "byteCount") and callable(obj.byteCount):  # older Qt
            try:
                return int(obj.byteCount())  # type: ignore[arg-type, return-value]
            except Exception:  # pragma: no cover
                pass
        if hasattr(obj, "nbytes"):
            try:
                return int(obj.nbytes)  # type: ignore[arg-type]
            except Exception:  # pragma: no cover
                pass
        if all(hasattr(obj, attr) for attr in ("width", "height")):
            try:
                return int(obj.width() * obj.height() * 4)  # type: ignore[arg-type]
            except Exception:  # pragma: no cover
                pass
        return 0  # Unknown – rely on tile count limit only
