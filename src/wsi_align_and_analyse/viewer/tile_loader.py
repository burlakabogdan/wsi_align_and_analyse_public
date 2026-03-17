from __future__ import annotations

"""Background tile-loading worker for the deep-zoom viewer.

The worker is created with a *batch* of tile coordinates and a reference to the
shared :class:`~wsi_align_and_analyse.viewer.tile_cache.TileCache`.  It loads
missing tiles via ``WSIImporter.read_region`` **off the UI thread** and emits a
Qt signal once each tile is ready.

Usage example
-------------
>>> reqs = [(level, x, y) for level, x, y in ...]
>>> worker = TileLoaderWorker(importer, reqs, cache)
>>> worker.tileReady.connect(on_tile_ready)
>>> worker.start()  # non-blocking – returns immediately
"""

from collections import deque
from pathlib import Path
from typing import Deque, Iterable, List, Sequence, Set, Tuple
import numpy as np

# from ..logging import get_logger
import logging

log = logging.getLogger(__name__) 

try:
    from PyQt6.QtCore import QObject, QThread, pyqtSignal  # type: ignore
    from PyQt6.QtGui import QImage, QPixmap  # type: ignore
except ModuleNotFoundError:  # pragma: no cover – allows import w/o Qt runtime
    QObject = object  # type: ignore  # noqa: N816
    QThread = object  # type: ignore  # noqa: N816
    QPixmap = object  # type: ignore  # noqa: N816
    pyqtSignal = lambda *_, **__: None  # type: ignore[misc]

try:
    from PyQt6.QtGui import QImage
except ModuleNotFoundError:  # pragma: no cover
    QImage = object  # type: ignore

from wsi_align_and_analyse.viewer.tile_cache import Key, TileCache
from ..utils.profiler_decorator import profile_function, profile_section

# Type alias for readability
TileCoord = Tuple[int, int, int]  # level, x, y



__all__ = ["TileLoaderWorker"]


class TileLoaderWorker(QThread):
    """Background worker that loads tiles and emits signals when ready."""

    # Emitted when a tile image is ready (GUI-thread-safe QImage)
    tileReady = pyqtSignal(int, int, int, QImage, float)  # type: ignore[var-annotated]
    _GAMMA_STEP = 0.05

    def __init__(
        self,
        importer: "WSIImporter",
        requests: List[TileCoord],
        cache: TileCache,
        *,
        slide_id: int | None = None,
        tile_size: int = 256,
        gamma: float = 1.0,
    ) -> None:
        super().__init__()
        self._importer = importer
        self._requests: Deque[TileCoord] = deque(requests)  # pending tile coords
        self._request_set: Set[TileCoord] = set(requests)
        self._cache = cache
        self._tile_size = tile_size
        self._gamma = self._quantize_gamma(gamma)
        self._prev_gamma = self._gamma
        self._lut_cache: dict[float, np.ndarray] = {}
        self._transfer_lut_cache: dict[Tuple[float, float], np.ndarray] = {}
        # Use provided slide_id for cache key consistency; fallback to unique importer id
        self._slide_id = slide_id if slide_id is not None else id(importer)
        self._abort = False

        # simple mutex to protect request list when accessed from GUI thread
        from threading import Lock
        self._lock: "Lock" = Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def enqueue(self, more: List[TileCoord], *, prioritize: bool = False) -> None:
        """Add *more* tile requests to the queue if not already present."""
        if not more:
            return

        with self._lock:
            if prioritize:
                for t in reversed(more):
                    if t in self._request_set:
                        continue
                    self._requests.appendleft(t)
                    self._request_set.add(t)
                return

            for t in more:
                if t in self._request_set:
                    continue
                self._requests.append(t)
                self._request_set.add(t)

    def set_gamma(self, gamma: float) -> None:
        """Update the gamma value for future processing."""
        gamma_q = self._quantize_gamma(gamma)
        with self._lock:
            if abs(gamma_q - self._gamma) < 1e-6:
                return
            self._prev_gamma = self._gamma
            self._gamma = gamma_q

    @classmethod
    def _quantize_gamma(cls, gamma: float) -> float:
        snapped = round(round(gamma / cls._GAMMA_STEP) * cls._GAMMA_STEP, 2)
        return max(0.1, min(3.0, snapped))

    def _apply_gamma_correction(self, img: QImage, gamma: float, source_gamma: float = 1.0) -> QImage:
        source_gamma_q = self._quantize_gamma(source_gamma)
        gamma_q = self._quantize_gamma(gamma)
        if abs(gamma_q - source_gamma_q) <= 1e-6:
            return img

        img = img.convertToFormat(QImage.Format.Format_RGBA8888)
        ptr = img.bits()
        ptr.setsize(img.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.width(), 4))

        lut = self._gamma_transfer_lut(source_gamma_q, gamma_q)
        arr[:, :, :3] = lut[arr[:, :, :3]]
        return img

    @classmethod
    def _build_gamma_lut(cls, gamma_q: float) -> np.ndarray:
        values = np.arange(256, dtype=np.float32) / 255.0
        corrected = np.power(values, 1.0 / gamma_q)
        return (corrected * 255.0).clip(0, 255).astype(np.uint8)

    def _gamma_lut(self, gamma_q: float) -> np.ndarray:
        lut = self._lut_cache.get(gamma_q)
        if lut is None:
            lut = self._build_gamma_lut(gamma_q)
            self._lut_cache[gamma_q] = lut
        return lut

    @classmethod
    def _build_gamma_transfer_lut(cls, source_gamma_q: float, target_gamma_q: float) -> np.ndarray:
        values = np.arange(256, dtype=np.float32) / 255.0
        exponent = source_gamma_q / target_gamma_q
        corrected = np.power(values, exponent)
        return (corrected * 255.0).clip(0, 255).astype(np.uint8)

    def _gamma_transfer_lut(self, source_gamma_q: float, target_gamma_q: float) -> np.ndarray:
        if abs(source_gamma_q - target_gamma_q) <= 1e-6:
            return np.arange(256, dtype=np.uint8)
        if abs(source_gamma_q - 1.0) <= 1e-6:
            return self._gamma_lut(target_gamma_q)

        key = (source_gamma_q, target_gamma_q)
        lut = self._transfer_lut_cache.get(key)
        if lut is None:
            lut = self._build_gamma_transfer_lut(source_gamma_q, target_gamma_q)
            self._transfer_lut_cache[key] = lut
        return lut

    # ------------------------------------------------------------------
    # Control helpers
    # ------------------------------------------------------------------
    def abort(self) -> None:  # noqa: D401 – simple verb
        """Request early termination. The thread will finish as soon as safe."""
        self._abort = True

    # ------------------------------------------------------------------
    # Thread entry-point
    # ------------------------------------------------------------------
    @profile_function(min_ms=20.0, tag="viewer.tile_loader", sample_rate=0.25)
    def run(self) -> None:  # type: ignore[override]
        # Process requests until queue exhausted or abort is flagged.
        while True:
            with self._lock:
                if not self._requests or self._abort:
                    break
                level, x, y = self._requests.popleft()
                self._request_set.discard((level, x, y))
                curr_gamma = self._gamma

            # Check cache with *current* gamma to avoid redundant load
            # Note: gamma might change during this iteration, which is fine.
            key: Key = (self._slide_id, level, x, y, round(curr_gamma, 2))
            with profile_section("TileLoaderWorker.cache_lookup", min_ms=1.0, tag="viewer.tile_loader", sample_rate=0.25):
                cached = self._cache.get(key)
            if cached is not None:
                continue

            # Fast path: reuse already cached neutral tile to avoid expensive I/O.
            # IMPORTANT: we only reuse gamma=1.0 as source to keep visual output
            # consistent across tiles after repeated gamma changes.
            if abs(curr_gamma - 1.0) > 1e-3:
                base_key: Key = (self._slide_id, level, x, y, 1.0)
                base_cached = self._cache.get(base_key)
                if base_cached is not None:
                    try:
                        if isinstance(base_cached, QImage):
                            img = base_cached.copy()
                        elif isinstance(base_cached, QPixmap):
                            img = base_cached.toImage().copy()
                        elif hasattr(base_cached, "toImage"):
                            img = base_cached.toImage().copy()
                        else:
                            img = None
                    except Exception:
                        img = None

                    if img is not None:
                        img = self._apply_gamma_correction(img, curr_gamma, 1.0)
                        self._cache.put(key, img)
                        self.tileReady.emit(level, x, y, img, curr_gamma)
                        continue

            try:
                # Obtain real downsample factor for this *level*; many formats
                # (NDPI, SVS) use non-power-of-two pyramids.  Fallback to 2**L.
                try:
                    scale = (
                        self._importer.metadata.level_downsamples[level]  # type: ignore[attr-defined]
                        if self._importer.metadata and level < len(self._importer.metadata.level_downsamples)
                        else 2 ** level
                    )
                except Exception:
                    scale = 2 ** level

                loc = (int(x * self._tile_size * scale), int(y * self._tile_size * scale))
                #logger.debug("Request level=%s x=%s y=%s", level, x, y)
                with profile_section("TileLoaderWorker.read_region", min_ms=5.0, tag="viewer.tile_loader", sample_rate=0.25):
                    arr = self._importer.read_region(loc, level, (self._tile_size, self._tile_size))  # type: ignore[attr-defined]
                if isinstance(arr, np.ndarray):
                    if arr.ndim == 3 and arr.shape[2] == 3:
                        h, w, _ = arr.shape
                        # Ensure contiguous RGB8 buffer; PyQt6 expects bytes/sip.voidptr, not memoryview
                        with profile_section("TileLoaderWorker.array_to_qimage", min_ms=2.0, tag="viewer.tile_loader", sample_rate=0.25):
                            buf: bytes = arr.tobytes(order="C")
                            img = QImage(buf, w, h, 3 * w, QImage.Format.Format_RGB888)  # type: ignore[attr-defined]
                            # The buffer must outlive QImage; copy() detaches storage
                            img = img.copy()
                    else:
                        raise ValueError("Expected RGB uint8 tile array")
                else:
                    img = arr  # assume QImage
            except Exception as exc:
                log.error(f"TileLoaderWorker: exception at level {level}, x={x}, y={y}, -> {exc}")
                if isinstance(exc, RecursionError):
                    # Slide driver went into recursion; stop trying further levels
                    continue
                # Fallback: attempt to fetch from coarser levels
                img = None  # type: ignore[assignment]
                # Limit alternative levels to available pyramid depth
                max_lvl = getattr(self._importer, "level_count", None)
                if not isinstance(max_lvl, int) or max_lvl <= 0:
                    max_lvl = level + 4  # conservative fallback
                max_lvl = min(max_lvl, level + 8)  # guard against runaway loops
                for alt_lvl in range(level + 1, max_lvl):
                    try:
                        # Downsample ratio between alternative and requested level
                        try:
                            ds_alt = (
                                self._importer.metadata.level_downsamples[alt_lvl]
                                if self._importer.metadata and alt_lvl < len(self._importer.metadata.level_downsamples)
                                else 2 ** alt_lvl
                            )
                            ds_req = (
                                self._importer.metadata.level_downsamples[level]
                                if self._importer.metadata and level < len(self._importer.metadata.level_downsamples)
                                else 2 ** level
                            )
                            scale_diff = ds_alt / ds_req
                        except Exception:
                            scale_diff = 2 ** (alt_lvl - level)
                        alt_x = int(x // scale_diff)
                        alt_y = int(y // scale_diff)
                        alt_loc = (int(alt_x * self._tile_size * ds_alt), int(alt_y * self._tile_size * ds_alt))
                        with profile_section("TileLoaderWorker.read_region_fallback", min_ms=5.0, tag="viewer.tile_loader", sample_rate=0.25):
                            img = self._importer.read_region(alt_loc, alt_lvl, (self._tile_size, self._tile_size))
                        if isinstance(img, np.ndarray):
                            h, w, _ = img.shape
                            with profile_section("TileLoaderWorker.array_to_qimage_fallback", min_ms=2.0, tag="viewer.tile_loader", sample_rate=0.25):
                                buf2: bytes = img.tobytes(order="C")
                                img = QImage(buf2, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                        break
                    except Exception as exc2:
                        log.error(f"TileLoaderWorker: alt_lvl {alt_lvl} failed {exc2}")
                        img = None  # keep trying
                if img is None:
                    # Could not retrieve tile at any coarser level – skip caching
                    continue

                # Upscale to requested tile size to avoid gaps
                if img.width() != self._tile_size or img.height() != self._tile_size:
                    img = img.scaled(self._tile_size, self._tile_size)  # type: ignore[attr-defined]

            # --- Apply gamma correction ------------------------------------
            # Capture gamma again to use the latest value
            with self._lock:
                proc_gamma = self._gamma
            if img is not None:
                if abs(proc_gamma - 1.0) > 1e-3:
                    with profile_section("TileLoaderWorker.apply_gamma", min_ms=2.0, tag="viewer.tile_loader", sample_rate=0.25):
                        img = img.convertToFormat(QImage.Format.Format_RGBA8888)
                        ptr = img.bits()
                        ptr.setsize(img.sizeInBytes())
                        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.width(), 4))
                        arr[:, :, :3] = self._gamma_lut(proc_gamma)[arr[:, :, :3]]

            # --- CACHE THE LOADED TILE ---
            if img is not None:
                # Use the gamma that was actually applied
                key = (self._slide_id, level, x, y, round(proc_gamma, 2))
                with profile_section("TileLoaderWorker.cache_put", min_ms=1.0, tag="viewer.tile_loader", sample_rate=0.25):
                    self._cache.put(key, img)

                # log.debug(f"Worker emitting tile {self._slide_id} {level} {x} {y} img is None? {img is None}")
            # Emit QImage; conversion to QPixmap happens in GUI thread
            with profile_section("TileLoaderWorker.emit_tile_ready", min_ms=1.0, tag="viewer.tile_loader", sample_rate=0.25):
                self.tileReady.emit(level, x, y, img, proc_gamma)

        # Thread exits automatically after loop

    # ------------------------------------------------------------------
    # Convenience representation – useful for debugging
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover
        cls = self.__class__.__name__
        return f"{cls}(n_reqs={len(self._requests)}, cache_size={len(self._cache)})"
