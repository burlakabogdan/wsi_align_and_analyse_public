from __future__ import annotations

"""QGraphicsItem responsible for drawing WSI tiles on demand.

The class cooperates with :py:class:`~wsi_align_and_analyse.viewer.tile_cache.TileCache`
for caching and :py:class:`~wsi_align_and_analyse.viewer.tile_loader.TileLoaderWorker`
for background loading.
"""

from typing import List, Set, Tuple, Optional
from math import log2
import numpy as np

try:
    from PyQt6.QtCore import QRectF, QPointF, Qt, QObject, pyqtSignal, QTimer, QSettings  # type: ignore
    from PyQt6.QtGui import QPainter, QPixmap, QImage, QTransform  # type: ignore
    from PyQt6.QtWidgets import QGraphicsObject  # type: ignore
except ModuleNotFoundError:  # pragma: no cover – allows headless import
    QGraphicsObject = object  # type: ignore  # noqa: N816
    QRectF = QPointF = QObject = object  # type: ignore
    QPainter = QPixmap = QImage = QTransform = object  # type: ignore
    Qt = object  # type: ignore
    pyqtSignal = object  # type: ignore
    QTimer = object # type: ignore

from wsi_align_and_analyse.viewer.tile_cache import Key, TileCache
from ..wsi.importer import WSIImporter
from wsi_align_and_analyse.viewer.tile_loader import TileCoord, TileLoaderWorker
# from wsi_align_and_analyse.logging import get_logger
import logging
from ..utils.profiler_decorator import profile_section

log = logging.getLogger(__name__)

__all__ = ["TileItem"]


class TileItem(QGraphicsObject):  # type: ignore[misc]
    """Graphics item that lazily draws WSI tiles."""
    _GAMMA_STEP = 0.05
    _MAX_GAMMA_CONVERSIONS_PER_PAINT = 8

    # Signal to request a tile: importer, level, x, y, self
    tileRequested = pyqtSignal(object, int, int, int, object)

    def __init__(
        self,
        importer: "WSIImporter",
        cache: TileCache,
        slide_dims: Tuple[int, int],
        *,
        preview_cache: Optional[TileCache] = None,
        slide_id: Optional[int] = None,
        level: int = 0,
        has_background: bool = False,
        tile_size: int = 256,
        parent: Optional[QGraphicsObject] = None,
    ) -> None:
        super().__init__(parent)
        self.setFlag(QGraphicsObject.GraphicsItemFlag.ItemUsesExtendedStyleOption)
        self.setFlag(QGraphicsObject.GraphicsItemFlag.ItemIsMovable)
        self.setFlag(QGraphicsObject.GraphicsItemFlag.ItemIsSelectable)
        self._importer = importer
        # Unique identifier used in cache keys – caller may supply DB id
        self._slide_id: int = slide_id if slide_id is not None else id(importer)
        self._cache = cache
        self._preview_cache = preview_cache
        self._slide_w, self._slide_h = slide_dims
        self._level = level
        self._has_background = has_background
        self._tile_size = tile_size
        self._preview_pixmap: Optional[QPixmap] = None
        # Gamma (brightness/contrast) value; 1.0 = neutral
        self._gamma: float = 1.0
        self._prev_gamma: float = 1.0
        
        # Delayed level change timer
        self._level_change_timer: Optional[QTimer] = None
        self._pending_level: Optional[int] = None
        self._batched_update_timer: Optional[QTimer] = None
        self._pending_update_rect: Optional[QRectF] = None
        self._batched_update_interval_ms = 16

        # Determine maximum available pyramid level from importer if possible
        lvl_cnt = (
            getattr(importer, "level_count", None)
            or getattr(importer, "get_level_count", lambda: None)()
        )
        if lvl_cnt is None:
            # Fallback – estimate assuming power-of-two pyramid down to <= tile size
            max_dim = max(self._slide_w, self._slide_h)
            lvl_cnt = int(max(0, round(log2(max_dim / tile_size)))) + 1
        # Some drivers report *level_count* larger than metadata
        # (e.g. includes virtual levels not present in level_downsamples).
        md_levels = None
        if hasattr(importer, "metadata") and importer.metadata:
            md_levels = len(getattr(importer.metadata, "level_downsamples", []))
        if md_levels is not None and md_levels > 0:
            lvl_cnt = min(lvl_cnt, md_levels)

        self._max_level = max(0, lvl_cnt - 1)

        # Hysteresis thresholds (empirical). factor = scale * downsample[level]
        if importer.metadata and importer.metadata.format_type == "ome-tiff":
            self._thr_up = 1.05  # +5 %
            self._thr_down = 0.8  # −20 %
        else:
            self._thr_up = 2.0
            self._thr_down = 0.5

        # Keep track of loaders to prevent GC during work
        self._active_loaders: Set[TileLoaderWorker] = set()
        self._gamma_transfer_luts: dict[tuple[float, float], np.ndarray] = {}
        self._set_preview_from_importer()
        self._init_batched_update_timer()

    @classmethod
    def _quantize_gamma(cls, gamma: float) -> float:
        snapped = round(round(gamma / cls._GAMMA_STEP) * cls._GAMMA_STEP, 2)
        return max(0.1, min(3.0, snapped))

    def _gamma_transfer_lut(self, source_gamma: float, target_gamma: float) -> np.ndarray:
        source_q = self._quantize_gamma(source_gamma)
        target_q = self._quantize_gamma(target_gamma)
        if abs(source_q - target_q) <= 1e-6:
            return np.arange(256, dtype=np.uint8)

        key = (source_q, target_q)
        lut = self._gamma_transfer_luts.get(key)
        if lut is None:
            values = np.arange(256, dtype=np.float32) / 255.0
            exponent = source_q / target_q
            corrected = np.power(values, exponent)
            lut = (corrected * 255.0).clip(0, 255).astype(np.uint8)
            self._gamma_transfer_luts[key] = lut
        return lut

    @staticmethod
    def _as_pixmap(value) -> Optional[QPixmap]:
        if isinstance(value, QPixmap):
            return value
        if isinstance(value, QImage):
            return QPixmap.fromImage(value)
        if hasattr(value, "toImage"):
            try:
                return QPixmap.fromImage(value.toImage())
            except Exception:
                return None
        return None

    @staticmethod
    def _as_qimage(value) -> Optional[QImage]:
        if isinstance(value, QImage):
            return value
        if isinstance(value, QPixmap):
            return value.toImage()
        if hasattr(value, "toImage"):
            try:
                return value.toImage()
            except Exception:
                return None
        return None

    def _remap_pixmap_gamma(self, pix: QPixmap, source_gamma: float, target_gamma: float) -> Optional[QPixmap]:
        source_q = self._quantize_gamma(source_gamma)
        target_q = self._quantize_gamma(target_gamma)
        if abs(source_q - target_q) <= 1e-6:
            return pix
        try:
            img = pix.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            ptr = img.bits()
            ptr.setsize(img.sizeInBytes())
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.width(), 4))
            arr[:, :, :3] = self._gamma_transfer_lut(source_q, target_q)[arr[:, :, :3]]
            return QPixmap.fromImage(img)
        except Exception:
            return None

    def _set_preview_from_importer(self) -> None:
        preview_key = (self._slide_id, -1, 0, 0, 1.0)
        if self._preview_cache is not None:
            cached_preview = self._preview_cache.get(preview_key)
            cached_pixmap = self._as_pixmap(cached_preview)
            if cached_pixmap is not None:
                self._preview_pixmap = cached_pixmap
                return

        preview = getattr(self._importer, "preview_thumbnail", None)
        if not isinstance(preview, np.ndarray):
            return
        if preview.ndim != 3 or preview.shape[2] != 3:
            return

        try:
            h, w, _ = preview.shape
            buf: bytes = preview.tobytes(order="C")
            img = QImage(buf, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._preview_pixmap = QPixmap.fromImage(img)
            if self._preview_cache is not None and self._preview_pixmap is not None:
                self._preview_cache.put(preview_key, self._preview_pixmap)
        except Exception:
            self._preview_pixmap = None

    def _draw_preview_background(self, painter: QPainter) -> None:
        if self._preview_pixmap is None:
            return
        painter.drawPixmap(self.boundingRect(), self._preview_pixmap, QRectF(0, 0, self._preview_pixmap.width(), self._preview_pixmap.height()))

    def _init_batched_update_timer(self) -> None:
        try:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._flush_pending_update)
            self._batched_update_timer = timer
        except Exception:
            self._batched_update_timer = None

    def _queue_batched_update(self, rect: QRectF) -> None:
        if rect.isEmpty():
            return

        if self._pending_update_rect is None:
            self._pending_update_rect = QRectF(rect)
        else:
            self._pending_update_rect = self._pending_update_rect.united(rect)

        timer = self._batched_update_timer
        if timer is None:
            self._flush_pending_update()
            return
        if not timer.isActive():
            timer.start(self._batched_update_interval_ms)

    def _flush_pending_update(self) -> None:
        rect = self._pending_update_rect
        self._pending_update_rect = None
        if rect is None or rect.isEmpty():
            return
        self.update(rect)

    def _cancel_batched_update(self) -> None:
        timer = self._batched_update_timer
        if timer is not None and timer.isActive():
            timer.stop()
        self._pending_update_rect = None

    # ------------------------------------------------------------------
    # Qt interface
    # ------------------------------------------------------------------
    def boundingRect(self) -> QRectF:  # type: ignore[override]
        return QRectF(0, 0, self._slide_w, self._slide_h)

    def paint(self, painter: QPainter, option, widget=None):  # type: ignore[override]
        # Enable bilinear filtering when Qt scales tiles
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._draw_preview_background(painter)

        # ---------------- level adjustment with hysteresis ------------
        try:
            s = painter.transform().m11()  # uniform scale (x)
        except AttributeError:
            s = 1.0  # headless tests – assume identity

        # Use real pyramid downsample factor for current level
        if (
            hasattr(self._importer, "metadata")
            and self._importer.metadata
            and self._level < len(self._importer.metadata.level_downsamples)
        ):
            ds_curr = self._importer.metadata.level_downsamples[self._level]
        else:
            ds_curr = 2 ** self._level

        # -------------------------------------------------------------
        new_level = self._level

        fmt = (
            getattr(self._importer.metadata, "format_type", None)
            if hasattr(self._importer, "metadata") and self._importer.metadata
            else None
        )

        if fmt == "ome-tiff":
            # finer level candidate
            if self._level > 0:
                ds_finer = (
                    self._importer.metadata.level_downsamples[self._level - 1]
                    if self._level - 1 < len(self._importer.metadata.level_downsamples)
                    else ds_curr / 2.0
                )
                ratio_up = ds_curr / ds_finer  # >1
                if s * ratio_up > self._thr_up:
                    new_level = self._level - 1

            # coarser level candidate
            if new_level == self._level and self._level < self._max_level:
                ds_coarse = (
                    self._importer.metadata.level_downsamples[self._level + 1]
                    if self._level + 1 < len(self._importer.metadata.level_downsamples)
                    else ds_curr * 2.0
                )
                ratio_down = ds_curr / ds_coarse  # <1
                if s * ratio_down < self._thr_down:
                    new_level = self._level + 1
        else:
            # Original absolute-factor method (works for regular 2× pyramids)
            factor = s * ds_curr
            if factor > self._thr_up and self._level > 0:
                new_level = self._level - 1
            elif factor < self._thr_down and self._level < self._max_level:
                new_level = self._level + 1

        # Clamp to valid pyramid range just in case
        if new_level < 0:
            new_level = 0
        if new_level > self._max_level:
            new_level = self._max_level

        # Apply level switch decision with delay
        if new_level != self._level:
            self._pending_level = new_level
            if self._level_change_timer is None:
                self._level_change_timer = QTimer()
                self._level_change_timer.setSingleShot(True)
                self._level_change_timer.timeout.connect(self._apply_pending_level_change)
            
            # Get delay from settings (default 50ms)
            settings = QSettings("WSIAlignAndAnalyse", "AppSettings")
            delay_ms = int(settings.value("performance/level_change_delay_ms", 50))
            self._level_change_timer.start(delay_ms)
        elif self._pending_level is not None and new_level == self._level:
             # If we moved back to the current level before timer fired, cancel pending change
             self._pending_level = None
             if self._level_change_timer:
                 self._level_change_timer.stop()

        # Determine visible tile coordinates for current level
        rect = option.exposedRect
        
        # Fix for opacity change causing full repaint:
        # Clip the exposed rect to the actual viewport to avoid trying to draw (and load)
        # tiles that are off-screen but requested by a full-item repaint.
        if widget:
            inv_t, ok = painter.transform().inverted()
            if ok:
                viewport_rect = QRectF(widget.rect())
                visible_rect = inv_t.mapRect(viewport_rect)
                rect = rect.intersected(visible_rect)

        with profile_section("TileItem.visible_tiles", min_ms=2.0, tag="viewer.paint", sample_rate=0.2):
            visible_tiles = self._tiles_in_rect(rect)
        gamma_key = self._quantize_gamma(self._gamma)
        gamma_conversions_left = self._MAX_GAMMA_CONVERSIONS_PER_PAINT
        
        missing: List[TileCoord] = []
        for level, x, y in visible_tiles:
            key: Key = (self._slide_id, level, x, y, gamma_key)
            pix = self._cache.get(key)
            
            # Real pixel-to-tile scale factor
            if (
                hasattr(self._importer, "metadata")
                and self._importer.metadata
                and level < len(self._importer.metadata.level_downsamples)
            ):
                scale = self._importer.metadata.level_downsamples[level]
            else:
                scale = 2 ** level
            
            px = x * self._tile_size * scale
            py = y * self._tile_size * scale
            
            # Destination rect, but clip width/height if tile crosses slide edge
            d_w = min(self._tile_size * scale, self._slide_w - px)
            d_h = min(self._tile_size * scale, self._slide_h - py)
            if d_w <= 0 or d_h <= 0:
                continue  # completely outside
            dest = QRectF(px, py, d_w, d_h)
            
            if pix is None:
                missing.append((level, x, y))
                
                # --- Visual Fallback Strategy ---
                fallback_pix = None
                fallback_source_gamma: Optional[float] = None
                fallback_exact = False
                
                # 1. Try previous gamma (prevents flickering during gamma drag)
                if hasattr(self, '_prev_gamma'):
                    prev_key = (self._slide_id, level, x, y, self._quantize_gamma(self._prev_gamma))
                    fallback_pix = self._cache.get(prev_key)
                    if fallback_pix is not None:
                        fallback_source_gamma = self._quantize_gamma(self._prev_gamma)
                        fallback_exact = True
                
                # 2. Try default gamma (1.0)
                if not fallback_pix and abs(self._gamma - 1.0) > 0.01:
                    def_key = (self._slide_id, level, x, y, 1.0)
                    fallback_pix = self._cache.get(def_key)
                    if fallback_pix is not None:
                        fallback_source_gamma = 1.0
                        fallback_exact = True
                
                # 3. Progressive Rendering (Zoom levels)
                if not fallback_pix:
                    # Try coarser levels (zoom out) - up to 3 levels up
                    for delta in range(1, 4):
                        fallback_level = level + delta
                        if fallback_level > self._max_level:
                            break
                        
                        factor = 2 ** delta
                        parent_x = x // factor
                        parent_y = y // factor
                        
                        # Try current gamma first, then default
                        fallback_key = (
                            self._slide_id,
                            fallback_level,
                            parent_x,
                            parent_y,
                            self._quantize_gamma(self._gamma),
                        )
                        parent_pix = self._cache.get(fallback_key)
                        if not parent_pix:
                             fallback_key = (self._slide_id, fallback_level, parent_x, parent_y, 1.0)
                             parent_pix = self._cache.get(fallback_key)

                        if parent_pix:
                            parent_pix = self._as_pixmap(parent_pix)
                            if parent_pix is None:
                                continue
                            
                            sub_x = (x % factor) * (self._tile_size // factor)
                            sub_y = (y % factor) * (self._tile_size // factor)
                            sub_w = self._tile_size // factor
                            sub_h = self._tile_size // factor
                            
                            fallback_pix = parent_pix.copy(sub_x, sub_y, sub_w, sub_h)
                            fallback_source_gamma = gamma_key if len(fallback_key) >= 5 and fallback_key[4] != 1.0 else 1.0
                            fallback_exact = False
                            break
                
                if fallback_pix:
                    fallback_pixmap = self._as_pixmap(fallback_pix)
                    if fallback_pixmap is None:
                        continue

                    source_gamma = fallback_source_gamma if fallback_source_gamma is not None else gamma_key
                    if abs(source_gamma - gamma_key) > 1e-6:
                        if gamma_conversions_left <= 0:
                            continue
                        converted = self._remap_pixmap_gamma(fallback_pixmap, source_gamma, gamma_key)
                        if converted is None:
                            continue
                        fallback_pixmap = converted
                        gamma_conversions_left -= 1
                        if fallback_exact:
                            cached_image = self._as_qimage(fallback_pixmap)
                            if cached_image is not None:
                                self._cache.put((self._slide_id, level, x, y, gamma_key), cached_image)

                    painter.drawPixmap(dest, fallback_pixmap, QRectF(0, 0, fallback_pixmap.width(), fallback_pixmap.height()))
                else:
                    # No fallback found - draw placeholder
                    if not self._has_background:
                        painter.fillRect(dest, Qt.GlobalColor.lightGray)
                
                continue

            if isinstance(pix, QImage):
                pix = QPixmap.fromImage(pix)
            src = QRectF(0, 0, dest.width() / scale, dest.height() / scale)
            painter.drawPixmap(dest, pix, src)  # draw full pixmap

        if missing:
            with profile_section("TileItem.start_loader", min_ms=2.0, tag="viewer.paint", sample_rate=0.2):
                self._start_loader(missing)

    def _apply_pending_level_change(self):
        """Slot called by timer to actually apply the level change."""
        if self._pending_level is not None and self._pending_level != self._level:
            # log.debug(f"Applying delayed level change: {self._level} -> {self._pending_level}")
            self._level = self._pending_level
            self._pending_level = None
            self._cancel_batched_update()
            self.update()

    def prefetch_initial_level(self):
        """Prefetch startup tiles, prioritizing currently visible viewport tiles."""
        if self._prefetch_from_views():
            return

        rect = self.boundingRect()
        with profile_section("TileItem.prefetch_initial_level.tiles", min_ms=2.0, tag="viewer.prefetch"):
            visible_tiles = self._tiles_in_rect(rect)
        missing = []
        for level, x, y in visible_tiles:
            key = (self._slide_id, level, x, y, self._quantize_gamma(self._gamma))
            if self._cache.get(key) is None:
                missing.append((level, x, y))
        
        if missing:
            with profile_section("TileItem.prefetch_initial_level.start_loader", min_ms=2.0, tag="viewer.prefetch"):
                self._start_loader(missing)

    def _prefetch_from_views(self) -> bool:
        """Prefetch using the active viewports when this item is already in a scene."""
        scene = self.scene()
        if scene is None:
            return False

        prefetched = False
        for view in scene.views():
            vp = view.viewport()
            if vp is None:
                continue
            try:
                rect_scene = view.mapToScene(vp.rect()).boundingRect()
                self.prefetch_visible(rect_scene)
                prefetched = True
            except Exception:
                continue
        return prefetched

    def prefetch_visible(self, viewport_rect_scene: QRectF, *, margin_tiles: int = 1) -> None:
        """Prefetch current-level tiles for the visible scene rect plus a margin."""
        local_rect = self.mapFromScene(viewport_rect_scene).boundingRect()
        if local_rect.isEmpty():
            return

        if (
            hasattr(self._importer, "metadata")
            and self._importer.metadata
            and self._level < len(self._importer.metadata.level_downsamples)
        ):
            scale = self._importer.metadata.level_downsamples[self._level]
        else:
            scale = 2 ** self._level

        margin_px = max(0.0, float(margin_tiles) * self._tile_size * scale)
        target_rect = local_rect.adjusted(-margin_px, -margin_px, margin_px, margin_px)
        target_rect = target_rect.intersected(self.boundingRect())
        if target_rect.isEmpty():
            return

        with profile_section("TileItem.prefetch_visible.tiles", min_ms=2.0, tag="viewer.prefetch"):
            visible_tiles = self._tiles_in_rect(target_rect)

        missing = []
        gamma_key = self._quantize_gamma(self._gamma)
        for level, x, y in visible_tiles:
            key = (self._slide_id, level, x, y, gamma_key)
            if self._cache.get(key) is None:
                missing.append((level, x, y))

        if missing:
            with profile_section("TileItem.prefetch_visible.start_loader", min_ms=2.0, tag="viewer.prefetch"):
                self._start_loader(missing)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _tiles_in_rect(self, rect: QRectF) -> List[TileCoord]:  # type: ignore[name-defined]
        """Return list of tile coords intersecting *rect* at current level."""
        # Real pixel-to-tile scale factor; pyramid levels are not always 2ⁿ.
        if (
            hasattr(self._importer, "metadata")
            and self._importer.metadata
            and self._level < len(self._importer.metadata.level_downsamples)
        ):
            scale = self._importer.metadata.level_downsamples[self._level]
        else:
            scale = 2 ** self._level
        ts = self._tile_size * scale
        left = int(rect.left() // ts)
        right = int(rect.right() // ts)
        top = int(rect.top() // ts)
        bottom = int(rect.bottom() // ts)

        # Clip tile indices so we never request data *outside* the real slide
        # bounds.  OpenSlide happily returns an all-black tile for such
        # coordinates which showed up as the black "glitch" wedges.

        max_tx = (self._slide_w - 1) // ts  # last valid tile index (x)
        max_ty = (self._slide_h - 1) // ts  # last valid tile index (y)

        coords: List[TileCoord] = []
        for ty in range(top, bottom + 1):
            if ty < 0 or ty > max_ty:
                continue
            for tx in range(left, right + 1):
                if 0 <= tx <= max_tx:
                    coords.append((self._level, tx, ty))
        return coords

    def _start_loader(self, requests: List[TileCoord]) -> None:
        # If a loader is already running, avoid spawning many threads – just
        # queue additional requests to the existing one to keep CPU usage low
        if self._active_loaders:
            # Pick an arbitrary active loader and enqueue extra requests
            worker: TileLoaderWorker = next(iter(self._active_loaders))
            worker.enqueue(requests, prioritize=True)
            return

        # Otherwise create a new loader thread
        worker = TileLoaderWorker(
            self._importer,
            requests,
            self._cache,
            slide_id=self._slide_id,
            gamma=self._quantize_gamma(self._gamma),
        )
        worker.tileReady.connect(self._on_tile_ready)  # type: ignore[attr-defined]
        worker.finished.connect(lambda: self._active_loaders.discard(worker))  # type: ignore[attr-defined]
        self._active_loaders.add(worker)
        worker.start()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------
    def _on_tile_ready(self, level: int, x: int, y: int, img: QImage, gamma_key: float) -> None:
        """Receive a loaded tile and update cache/viewport."""
        if img is None:
            return
        # If the tile has an alpha channel, composite over white.
        if img.hasAlphaChannel():
            opaque = QImage(img.size(), QImage.Format.Format_RGB888)
            opaque.fill(Qt.GlobalColor.white)
            painter = QPainter(opaque)
            painter.drawImage(0, 0, img)
            painter.end()
            img = opaque

        pix = QPixmap.fromImage(img)
        # Compute drawing scale matching `_tiles_in_rect`.
        if (
            hasattr(self._importer, "metadata")
            and self._importer.metadata
            and level < len(self._importer.metadata.level_downsamples)
        ):
            scale = self._importer.metadata.level_downsamples[level]
        else:
            scale = 2 ** level
        px = x * self._tile_size * scale
        py = y * self._tile_size * scale
        self._queue_batched_update(QRectF(px, py, pix.width() * scale, pix.height() * scale))

    def set_affine_transform(
        self,
        m00: float,
        m01: float,
        m02: float,
        m10: float,
        m11: float,
        m12: float,
    ) -> None:
        """Apply a 2-D affine transform (first two rows of 3×3 matrix)."""
        self.setTransform(QTransform(m00, m10, m01, m11, m02, m12))

    # ------------------------------------------------------------------
    # Gamma setter
    # ------------------------------------------------------------------

    def set_gamma(self, gamma: float) -> None:
        """Update gamma and refresh view."""
        gamma_q = self._quantize_gamma(gamma)
        if abs(gamma_q - self._gamma) < 1e-3:
            return
        self._prev_gamma = self._gamma
        self._gamma = gamma_q
        
        # Update existing loaders with new gamma instead of aborting
        for worker in self._active_loaders:
            worker.set_gamma(gamma_q)

        self._cancel_batched_update()
        self.update()
