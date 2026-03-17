"""OverlayTileItem — composite QGraphicsObject for Visual QA modes.

Renders two WSI slides simultaneously using either:
- RGB False-Color Overlay  (ref → R, mov → G)
- Dynamic Checkerboard     (alternating N×N cells)

The item owns *two* importers (ref/mov) and uses the shared TileCache with
compound cache keys so it does not collide with normal TileItem entries.
Tile loading is delegated to two TileLoaderWorker threads (one per slide),
and compositing happens in the GUI thread via logic.visual_qa functions.
"""
from __future__ import annotations

from math import hypot, log2
from typing import Dict, List, Optional, Set, Tuple

try:
    from PyQt6.QtCore import QObject, QRectF, QPointF, Qt, QTimer, QSettings, pyqtSignal, QRunnable, QThreadPool
    from PyQt6.QtGui import QPainter, QPixmap, QImage, QTransform
    from PyQt6.QtWidgets import QGraphicsObject
except ModuleNotFoundError:  # pragma: no cover – headless
    QGraphicsObject = object  # type: ignore
    QRectF = QPointF = QObject = object  # type: ignore
    QPainter = QPixmap = QImage = QTransform = object  # type: ignore
    Qt = object  # type: ignore
    pyqtSignal = object  # type: ignore
    QTimer = object  # type: ignore
    QRunnable = object  # type: ignore
    QThreadPool = object  # type: ignore

import numpy as np
import logging
import threading
import cv2

from wsi_align_and_analyse.viewer.tile_cache import Key, TileCache
from wsi_align_and_analyse.viewer.tile_loader import TileCoord, TileLoaderWorker
from wsi_align_and_analyse.viewer.view_mode import ViewMode
from wsi_align_and_analyse.logic.visual_qa import (
    blend_overlay,
    build_checkerboard,
    build_deform_grid,
    build_jacobian_overlay,
    compute_jacobian_map,
)
from wsi_align_and_analyse.logic.tile_warp import (
    compute_moving_source_patch_bounds,
    warp_tile_to_reference,
)

log = logging.getLogger(__name__)

__all__ = ["OverlayTileItem"]

# Suffix added to slide_id when building overlay-specific cache keys so they
# don't clash with individual TileItem entries for the same slide.
_OVERLAY_REF_SUFFIX = 0x10000000
_OVERLAY_MOV_SUFFIX = 0x20000000


def _is_deleted_overlay_error(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "OverlayTileItem has been deleted" in str(exc)


class _CompositeWorker(QRunnable):  # type: ignore[misc]
    """QThreadPool worker: composites ref+mov arrays off the UI thread.

    When done, emits item.composite_ready signal (connected in OverlayTileItem)
    so the UI thread can safely update the display.
    """

    def __init__(self, item: "OverlayTileItem", level: int, tx: int, ty: int,
                 arr_ref: Optional[np.ndarray], arr_mov: Optional[np.ndarray],
                 output_shape: Optional[Tuple[int, int]] = None) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._item = item
        self._level = level
        self._tx = tx
        self._ty = ty
        self._arr_ref = arr_ref
        self._arr_mov = arr_mov
        if output_shape is not None:
            self._output_shape = output_shape
        elif arr_ref is not None:
            self._output_shape = arr_ref.shape[:2]
        else:
            self._output_shape = (0, 0)
        # Snapshot rendering params at construction time to avoid race conditions
        self._mode = item._mode
        self._opacity_ref = item._opacity_ref
        self._opacity_mov = item._opacity_mov
        self._cell_size = item._cell_size
        self._deform_grid_spacing = item._deform_grid_spacing
        self._grid_offset_x = item._grid_offset_x
        self._grid_offset_y = item._grid_offset_y
        self._deform_grid_deformed: bool = item._deform_grid_deformed
        self._deform_warp_field = item._deform_warp_field
        self._tps_warp_field = item._tps_warp_field
        self._warp_token = item._warp_token
        self._flashlight_gamma_mov = float(getattr(item, "_flashlight_gamma_mov", 1.0))
        self._rel_M = None if item._rel_M is None else np.array(item._rel_M, copy=True)

    def run(self) -> None:  # type: ignore[override]
        item = self._item
        key = (self._level, self._tx, self._ty)
        try:
            if getattr(item, "_disposed", False):
                return
            tile_origin_x = self._tx * item._tile_size
            tile_origin_y = self._ty * item._tile_size
            out_shape = self._output_shape
            if out_shape[0] <= 0 or out_shape[1] <= 0:
                return

            if self._mode == ViewMode.OVERLAY:
                if self._arr_ref is None:
                    return
                arr_mov = item._load_image_comparison_tile(
                    self._level,
                    self._tx,
                    self._ty,
                    output_shape=out_shape,
                    affine_matrix=self._rel_M,
                    tps_warp_field=self._tps_warp_field,
                    cached_arr_mov=self._arr_mov,
                )
                composite = blend_overlay(
                    self._arr_ref, arr_mov,
                    opacity_ref=self._opacity_ref,
                    opacity_mov=self._opacity_mov,
                )
            elif self._mode == ViewMode.DEFORM_GRID:
                arr_mov = item._load_image_comparison_tile(
                    self._level,
                    self._tx,
                    self._ty,
                    output_shape=out_shape,
                    affine_matrix=self._rel_M,
                    tps_warp_field=None,
                    cached_arr_mov=self._arr_mov,
                )
                composite = build_deform_grid(
                    arr_mov,
                    grid_step_px=self._deform_grid_spacing,
                    tile_origin_x=tile_origin_x,
                    tile_origin_y=tile_origin_y,
                    warp_field=self._deform_warp_field if self._deform_grid_deformed else None,
                    level=self._level,
                )
            elif self._mode == ViewMode.JACOBIAN:
                composite = item._build_jacobian_tile(
                    self._level,
                    self._tx,
                    self._ty,
                    output_shape=out_shape,
                    warp_field=self._tps_warp_field,
                    base_tile=self._arr_ref,
                )
            elif self._mode == ViewMode.FLASHLIGHT:
                composite = item._load_image_comparison_tile(
                    self._level,
                    self._tx,
                    self._ty,
                    output_shape=out_shape,
                    affine_matrix=self._rel_M,
                    tps_warp_field=self._tps_warp_field,
                    cached_arr_mov=self._arr_mov,
                    raw_gamma=self._flashlight_gamma_mov,
                )
            else:
                # CHECKERBOARD
                if self._arr_ref is None:
                    return
                arr_mov = item._load_image_comparison_tile(
                    self._level,
                    self._tx,
                    self._ty,
                    output_shape=out_shape,
                    affine_matrix=self._rel_M,
                    tps_warp_field=self._tps_warp_field,
                    cached_arr_mov=self._arr_mov,
                )
                composite = build_checkerboard(
                    self._arr_ref, arr_mov,
                    cell_size_px=self._cell_size,
                    offset_x=self._grid_offset_x,
                    offset_y=self._grid_offset_y,
                    tile_origin_x=tile_origin_x,
                    tile_origin_y=tile_origin_y,
                )
            # Build raw bytes; QPixmap must be created in the GUI thread
            h, w = composite.shape[:2]
            rgb = np.ascontiguousarray(composite[:, :, :3])
            # Signal carries raw bytes + dimensions + params snapshot; GUI thread builds QPixmap
            if getattr(item, "_disposed", False):
                return
            try:
                item.composite_ready.emit(self._level, self._tx, self._ty,
                                          rgb.tobytes(), w, h,
                                          self._mode.value, self._cell_size,
                                          self._deform_grid_deformed,
                                          self._warp_token)
            except RuntimeError as exc:
                if _is_deleted_overlay_error(exc):
                    return
                raise
        except Exception as exc:
            if not _is_deleted_overlay_error(exc):
                log.error("CompositeWorker error at (%d,%d,%d): %s",
                          self._level, self._tx, self._ty, exc)
        finally:
            try:
                with item._composite_lock:
                    item._pending_composites.discard(key)
            except RuntimeError as exc:
                if not _is_deleted_overlay_error(exc):
                    raise


class OverlayTileItem(QGraphicsObject):  # type: ignore[misc]
    """Composite graphics item rendering two slides in Visual QA mode."""
    _GAMMA_STEP = 0.05

    # Emitted by _CompositeWorker from a pool thread; received in GUI thread.
    # Args: level, tx, ty, rgb_bytes, width, height, mode_value, cell_size, deform_deformed
    composite_ready = pyqtSignal(int, int, int, bytes, int, int, str, int, bool, int)  # type: ignore[var-annotated]

    def __init__(
        self,
        importer_ref,
        importer_mov,
        slide_id_ref: int,
        slide_id_mov: int,
        raw_cache: TileCache,
        composite_cache: TileCache,
        slide_dims: Tuple[int, int],
        *,
        mode: ViewMode = ViewMode.OVERLAY,
        level: int = 0,
        tile_size: int = 256,
        opacity_ref: float = 1.0,
        opacity_mov: float = 1.0,
        cell_size: int = 256,
        deform_grid_spacing: int = 256,
        grid_offset_x: int = 0,
        grid_offset_y: int = 0,
        flashlight_gamma_ref: float = 1.0,
        flashlight_gamma_mov: float = 1.0,
        transform_ref: Optional[QTransform] = None,
        transform_mov: Optional[QTransform] = None,
        tps_warp_field=None,
        parent: Optional[QGraphicsObject] = None,
    ) -> None:
        super().__init__(parent)
        self.setFlag(QGraphicsObject.GraphicsItemFlag.ItemUsesExtendedStyleOption)

        self._importer_ref = importer_ref
        self._importer_mov = importer_mov
        self._slide_id_ref = slide_id_ref
        self._slide_id_mov = slide_id_mov
        self._cache = raw_cache
        self._composite_cache = composite_cache
        self._slide_w, self._slide_h = slide_dims
        self._mode = mode
        self._tile_size = tile_size
        self._opacity_ref = max(0.0, min(1.0, opacity_ref))
        self._opacity_mov = max(0.0, min(1.0, opacity_mov))
        self._cell_size = max(1, cell_size)
        self._deform_grid_spacing = max(1, deform_grid_spacing)
        self._grid_offset_x = grid_offset_x
        self._grid_offset_y = grid_offset_y

        # Scene transforms for ref and mov (include pos + item.transform())
        # Used to warp mov tiles into ref coordinate space
        self._transform_ref: QTransform = transform_ref if transform_ref is not None else QTransform()
        self._transform_mov: QTransform = transform_mov if transform_mov is not None else QTransform()
        # Pre-compute the relative numpy affine matrix (mov→ref) at pixel level
        self._rel_M: Optional[np.ndarray] = None
        self._update_rel_transform()

        # Flashlight mode: circular spotlight revealing ref slide
        self._flashlight_radius: int = 200  # in screen pixels
        self._flashlight_gamma_ref: float = self._quantize_gamma(flashlight_gamma_ref)
        self._flashlight_gamma_mov: float = self._quantize_gamma(flashlight_gamma_mov)
        self._cursor_item_pos: Optional[QPointF] = None  # cursor in item coords

        # Deformation Grid mode: regular vs TPS-warped grid
        self._deform_grid_deformed: bool = False
        self._deform_warp_field = None  # TPSWarpField or None
        self._tps_warp_field = tps_warp_field
        self._warp_token: int = 0

        # Current pyramid level (shared across both importers)
        self._level: int = max(0, level)
        self._pending_level: Optional[int] = None
        self._level_change_timer: Optional[QTimer] = None
        self._batched_update_timer: Optional[QTimer] = None
        self._pending_update_rect: Optional[QRectF] = None
        self._batched_update_interval_ms = 16

        # Determine maximum pyramid level from ref importer
        lvl_cnt = getattr(importer_ref, "level_count", None)
        if lvl_cnt is None:
            max_dim = max(self._slide_w, self._slide_h)
            lvl_cnt = int(max(0, round(log2(max_dim / tile_size)))) + 1
        if hasattr(importer_ref, "metadata") and importer_ref.metadata:
            md = len(getattr(importer_ref.metadata, "level_downsamples", []))
            if md > 0:
                lvl_cnt = min(lvl_cnt, md)
        self._max_level = max(0, lvl_cnt - 1)

        # Active loader threads (keyed by ref/mov flag)
        self._active_loaders_ref: Set[TileLoaderWorker] = set()
        self._active_loaders_mov: Set[TileLoaderWorker] = set()

        # Keys currently being composited in background to avoid double-submit
        self._pending_composites: Set[Tuple[int, int, int]] = set()
        self._composite_lock = threading.Lock()
        self._thread_pool = QThreadPool.globalInstance()
        self._gamma_lut_cache: Dict[float, np.ndarray] = {}
        self._warp_cache_token: int = 0
        self._raw_array_cache = TileCache(
            max_tiles=max(256, getattr(self._cache, "max_tiles", 512)),
            max_bytes=getattr(self._cache, "max_bytes", None),
        )
        self._warped_mov_cache = TileCache(
            max_tiles=max(128, getattr(self._composite_cache, "max_tiles", 256)),
            max_bytes=getattr(self._composite_cache, "max_bytes", None),
        )
        self._disposed: bool = False
        # Connect signal to GUI-thread slot
        self.composite_ready.connect(self._on_composite_ready)
        self._init_batched_update_timer()

    @classmethod
    def _quantize_gamma(cls, gamma: float) -> float:
        snapped = round(round(float(gamma) / cls._GAMMA_STEP) * cls._GAMMA_STEP, 2)
        return max(0.1, min(3.0, snapped))

    def _raw_gamma_for_mode(self, *, ref: bool) -> float:
        if self._mode != ViewMode.FLASHLIGHT:
            return 1.0
        return self._flashlight_gamma_ref if ref else self._flashlight_gamma_mov

    def _gamma_lut(self, gamma: float) -> np.ndarray:
        gamma_q = self._quantize_gamma(gamma)
        lut = self._gamma_lut_cache.get(gamma_q)
        if lut is None:
            values = np.arange(256, dtype=np.float32) / 255.0
            corrected = np.power(values, 1.0 / gamma_q)
            lut = (corrected * 255.0).clip(0, 255).astype(np.uint8)
            self._gamma_lut_cache[gamma_q] = lut
        return lut

    def _apply_gamma_to_patch(self, patch: np.ndarray, gamma: float) -> np.ndarray:
        gamma_q = self._quantize_gamma(gamma)
        if abs(gamma_q - 1.0) <= 1e-3:
            return patch

        arr = np.asarray(patch)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr.copy())
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr[:, :, :3] = self._gamma_lut(gamma_q)[arr[:, :, :3]]
        return arr

    # ------------------------------------------------------------------
    # Qt interface
    # ------------------------------------------------------------------

    def boundingRect(self) -> QRectF:  # type: ignore[override]
        return QRectF(0, 0, self._slide_w, self._slide_h)

    def shutdown(self) -> None:
        """Stop accepting new work before the item is removed from the scene."""
        self._disposed = True
        self._cancel_batched_update()
        try:
            self.composite_ready.disconnect(self._on_composite_ready)
        except Exception:
            pass
        for worker in list(self._active_loaders_ref):
            try:
                worker.abort()
            except Exception:
                pass
        for worker in list(self._active_loaders_mov):
            try:
                worker.abort()
            except Exception:
                pass
        self._active_loaders_ref.clear()
        self._active_loaders_mov.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._composite_cache.clear()
        self._raw_array_cache.clear()
        self._warped_mov_cache.clear()
        self.hide()

    def _init_batched_update_timer(self) -> None:
        try:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._flush_pending_update)
            self._batched_update_timer = timer
        except Exception:
            self._batched_update_timer = None

    def _queue_batched_update(self, rect: QRectF) -> None:
        if self._disposed or rect.isEmpty():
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
        if self._disposed or rect is None or rect.isEmpty():
            return
        self.update(rect)

    def _cancel_batched_update(self) -> None:
        timer = self._batched_update_timer
        if timer is not None and timer.isActive():
            timer.stop()
        self._pending_update_rect = None

    def _invalidate_warped_moving_cache(self) -> None:
        self._warp_cache_token += 1
        self._warped_mov_cache.clear()

    def _flashlight_item_radius(self, radius_px: Optional[int] = None) -> float:
        radius_screen = float(max(1, radius_px if radius_px is not None else self._flashlight_radius))
        scene = self.scene()
        if scene is None:
            return radius_screen

        item_origin = self.mapToScene(QPointF(0.0, 0.0))
        item_x = self.mapToScene(QPointF(1.0, 0.0))
        item_y = self.mapToScene(QPointF(0.0, 1.0))
        pixels_per_item_unit: List[float] = []
        for view in scene.views():
            try:
                p0 = view.mapFromScene(item_origin)
                px = view.mapFromScene(item_x)
                py = view.mapFromScene(item_y)
                sx = hypot(float(px.x() - p0.x()), float(px.y() - p0.y()))
                sy = hypot(float(py.x() - p0.x()), float(py.y() - p0.y()))
                scale = max(sx, sy)
                if scale > 1e-6:
                    pixels_per_item_unit.append(scale)
            except Exception:
                continue

        if not pixels_per_item_unit:
            return radius_screen
        return radius_screen / min(pixels_per_item_unit)

    def _flashlight_dirty_rect(
        self,
        center: Optional[QPointF],
        *,
        radius_px: Optional[int] = None,
    ) -> Optional[QRectF]:
        if center is None:
            return None

        radius_item = self._flashlight_item_radius(radius_px)
        border_pad = max(2.0, self._flashlight_item_radius(4))
        rect = QRectF(
            center.x() - radius_item - border_pad,
            center.y() - radius_item - border_pad,
            2.0 * (radius_item + border_pad),
            2.0 * (radius_item + border_pad),
        )
        try:
            rect = rect.intersected(self.boundingRect())
        except Exception:
            pass
        return rect if not rect.isEmpty() else None

    def _update_flashlight_region(
        self,
        *,
        previous_center: Optional[QPointF],
        new_center: Optional[QPointF],
        previous_radius_px: Optional[int] = None,
        new_radius_px: Optional[int] = None,
    ) -> None:
        if self._mode != ViewMode.FLASHLIGHT:
            self.update()
            return

        dirty: Optional[QRectF] = None
        for rect in (
            self._flashlight_dirty_rect(previous_center, radius_px=previous_radius_px),
            self._flashlight_dirty_rect(new_center, radius_px=new_radius_px),
        ):
            if rect is None:
                continue
            dirty = QRectF(rect) if dirty is None else dirty.united(rect)

        if dirty is None or dirty.isEmpty():
            self.update()
            return
        self.update(dirty)

    def _paint_flashlight_overlay(self, painter: QPainter, option, widget=None) -> None:
        """Paint moving slide normally, then reveal ref inside a circular spotlight."""
        from PyQt6.QtGui import QPainterPath
        from PyQt6.QtCore import QRectF as _QRectF

        cursor = self._cursor_item_pos
        if cursor is None:
            return

        # Convert radius from screen pixels to item (slide) pixels
        scale = painter.transform().m11() or 1.0
        radius_item = self._flashlight_radius / scale

        # Pass 1 is handled by the normal paint path: the cached composite tile for
        # FLASHLIGHT is the warped moving slide only. Here we only reveal the
        # reference slide inside the circular spotlight.

        # --- Pass 2: clip to circle, draw REF tiles ---
        path = QPainterPath()
        path.addEllipse(cursor, radius_item, radius_item)
        painter.save()
        painter.setClipPath(path)

        rect = option.exposedRect
        if widget:
            inv_t, ok = painter.transform().inverted()
            if ok:
                from PyQt6.QtCore import QRectF as _R
                visible_rect = inv_t.mapRect(_R(widget.rect()))
                rect = rect.intersected(visible_rect)

        missing_ref_tiles: List[TileCoord] = []
        for level, tx, ty in self._tiles_in_rect(rect):
            scale_ds = self._downsample(level, self._importer_ref)
            px = round(tx * self._tile_size * scale_ds)
            py = round(ty * self._tile_size * scale_ds)
            px_end = round(min((tx + 1) * self._tile_size * scale_ds, self._slide_w))
            py_end = round(min((ty + 1) * self._tile_size * scale_ds, self._slide_h))
            d_w = px_end - px
            d_h = py_end - py
            if d_w <= 0 or d_h <= 0:
                continue
            dest = QRectF(px, py, d_w, d_h)
            cached_ref = self._lookup_cached_raw_tile(ref=True, level=level, tx=tx, ty=ty)
            if cached_ref is not None:
                if isinstance(cached_ref, QImage):
                    cached_ref = QPixmap.fromImage(cached_ref)
                painter.drawPixmap(dest, cached_ref,
                                   QRectF(0, 0, cached_ref.width(), cached_ref.height()))
            else:
                missing_ref_tiles.append((level, tx, ty))

        if missing_ref_tiles:
            self._start_loader(missing_ref_tiles, ref=True)

        painter.restore()

        # Draw thin circle border around the spotlight
        from PyQt6.QtGui import QPen
        from PyQt6.QtCore import QRectF as _QRectF2
        pen = QPen(Qt.GlobalColor.white, 2.0 / scale)
        pen.setCosmetic(False)
        painter.save()
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(cursor, radius_item, radius_item)
        painter.restore()

    def paint(self, painter: QPainter, option, widget=None) -> None:  # type: ignore[override]
        smooth = (self._mode in (ViewMode.OVERLAY, ViewMode.FLASHLIGHT))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)

        # --- Level hysteresis (simplified, using ref importer) ---
        try:
            s = painter.transform().m11()
        except AttributeError:
            s = 1.0

        ds_curr = self._downsample(self._level, self._importer_ref)
        new_level = self._level

        factor = s * ds_curr
        if factor > 2.0 and self._level > 0:
            new_level = self._level - 1
        elif factor < 0.5 and self._level < self._max_level:
            new_level = self._level + 1

        if new_level != self._level:
            self._pending_level = new_level
            if self._level_change_timer is None:
                self._level_change_timer = QTimer()
                self._level_change_timer.setSingleShot(True)
                self._level_change_timer.timeout.connect(self._apply_pending_level)
            settings = QSettings("WSIAlignAndAnalyse", "AppSettings")
            delay_ms = int(settings.value("performance/level_change_delay_ms", 50))
            self._level_change_timer.start(delay_ms)

        # --- Determine visible tiles ---
        rect = option.exposedRect
        if widget:
            inv_t, ok = painter.transform().inverted()
            if ok:
                visible_rect = inv_t.mapRect(QRectF(widget.rect()))
                rect = rect.intersected(visible_rect)

        visible_tiles = self._tiles_in_rect(rect)

        missing_ref: List[TileCoord] = []
        missing_mov: List[TileCoord] = []
        needs_cached_mov = self._mode_needs_moving_tile(self._mode) and not self._requires_patch_based_moving()

        for level, tx, ty in visible_tiles:
            scale = self._downsample(level, self._importer_ref)
            # Round to integer pixels to eliminate subpixel seams between tiles
            px = round(tx * self._tile_size * scale)
            py = round(ty * self._tile_size * scale)
            px_end = round(min((tx + 1) * self._tile_size * scale, self._slide_w))
            py_end = round(min((ty + 1) * self._tile_size * scale, self._slide_h))
            d_w = px_end - px
            d_h = py_end - py
            if d_w <= 0 or d_h <= 0:
                continue
            dest = QRectF(px, py, d_w, d_h)

            composite_key = (level, tx, ty)
            comp_pix = self._composite_cache.get(self._composite_cache_key(*composite_key))

            if comp_pix is not None:
                painter.drawPixmap(dest, comp_pix, QRectF(0, 0, comp_pix.width(), comp_pix.height()))
                continue

            # Fetch both tiles from cache
            # gamma key must match what TileLoaderWorker stores: round(gamma, 2)
            pix_ref = self._lookup_cached_raw_tile(ref=True, level=level, tx=tx, ty=ty)
            pix_mov = self._lookup_cached_raw_tile(ref=False, level=level, tx=tx, ty=ty) if needs_cached_mov else None

            if pix_ref is None:
                missing_ref.append((level, tx, ty))
            if needs_cached_mov and pix_mov is None:
                missing_mov.append((level, tx, ty))

            if pix_ref is not None and (not needs_cached_mov or pix_mov is not None):
                self._try_submit_composite(level, tx, ty)

            # While composite (or raw tiles) is not ready, try a coarser
            # level composite as a scaled placeholder (progressive rendering).
            if self._composite_cache.get(self._composite_cache_key(*composite_key)) is None:
                fallback = self._find_coarser_composite(level, tx, ty)
                if fallback is not None:
                    painter.drawPixmap(dest, fallback,
                                       QRectF(0, 0, fallback.width(), fallback.height()))
                elif self._mode == ViewMode.FLASHLIGHT:
                    # In flashlight mode, avoid drawing REF fallback tiles in the base pass.
                    # Mixing base MOV composites with REF placeholders creates a checkerboard
                    # appearance during gamma transitions.
                    mov_fallback = self._cache_tile_to_pixmap(
                        self._lookup_cached_raw_tile(ref=False, level=level, tx=tx, ty=ty)
                    )
                    if mov_fallback is None:
                        mov_fallback = self._find_coarser_raw_tile(ref=False, level=level, tx=tx, ty=ty)
                    if mov_fallback is not None:
                        painter.drawPixmap(
                            dest,
                            mov_fallback,
                            QRectF(0, 0, mov_fallback.width(), mov_fallback.height()),
                        )
                    else:
                        painter.fillRect(dest, Qt.GlobalColor.lightGray)
                elif pix_ref is not None:
                    ref_pix = self._cache_tile_to_pixmap(pix_ref)
                    if ref_pix is not None:
                        painter.drawPixmap(dest, ref_pix, QRectF(0, 0, ref_pix.width(), ref_pix.height()))
                else:
                    ref_fallback = self._get_reference_tile_fallback(level, tx, ty)
                    if ref_fallback is not None:
                        painter.drawPixmap(
                            dest,
                            ref_fallback,
                            QRectF(0, 0, ref_fallback.width(), ref_fallback.height()),
                        )
                    else:
                        painter.fillRect(dest, Qt.GlobalColor.lightGray)

        if missing_ref:
            self._start_loader(missing_ref, ref=True)
        if needs_cached_mov and missing_mov:
            self._start_loader(missing_mov, ref=False)

        # Flashlight: draw ref tiles inside a circular spotlight on top
        if self._mode == ViewMode.FLASHLIGHT:
            self._paint_flashlight_overlay(painter, option, widget)

    # ------------------------------------------------------------------
    # Public parameter setters
    # ------------------------------------------------------------------

    def update_transforms(
        self, transform_ref: QTransform, transform_mov: QTransform
    ) -> None:
        """Update scene transforms and recompute relative warp matrix."""
        self._transform_ref = transform_ref
        self._transform_mov = transform_mov
        self._update_rel_transform()
        self._warp_token += 1
        self._invalidate_warped_moving_cache()
        self._composite_cache.clear()
        self._cancel_batched_update()
        self.update()

    def _update_rel_transform(self) -> None:
        """Pre-compute the 2x3 affine sampling matrix mapping ref-local -> mov-local.

        ``self._transform_mov`` stores the moving slide expressed in reference
        local coordinates, i.e. a forward transform ``mov_local -> ref_local``.
        The image warp needs the inverse mapping ``ref_local -> mov_local`` so
        destination pixels in the reference tile can be sampled from the moving
        slide.
        """
        try:
            forward = self._transform_mov  # maps mov-local → ref-local
            if forward.isIdentity():
                self._rel_M = None
                return
            inverse, ok = forward.inverted()
            if not ok:
                self._rel_M = None
                return
            self._rel_M = np.array(
                [
                    [inverse.m11(), inverse.m21(), inverse.dx()],
                    [inverse.m12(), inverse.m22(), inverse.dy()],
                ],
                dtype=np.float64,
            )
        except Exception:
            self._rel_M = None

    def set_mode(self, mode: ViewMode) -> None:
        if mode == self._mode:
            return
        self._mode = mode
        self._composite_cache.clear()
        self._cancel_batched_update()
        self.update()

    def set_tps_warp_field(self, warp_field=None) -> None:
        self._tps_warp_field = warp_field
        self._warp_token += 1
        self._invalidate_warped_moving_cache()
        self._composite_cache.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._cancel_batched_update()
        self._prefetch_from_views()
        self.update()

    def set_flashlight_radius(self, radius: int) -> None:
        self._flashlight_radius = max(10, radius)
        if self._mode == ViewMode.FLASHLIGHT:
            self._cancel_batched_update()
            self.update()

    def set_flashlight_slide_gamma(self, *, ref_gamma: float, mov_gamma: float) -> None:
        ref_q = self._quantize_gamma(ref_gamma)
        mov_q = self._quantize_gamma(mov_gamma)
        if abs(ref_q - self._flashlight_gamma_ref) < 1e-6 and abs(mov_q - self._flashlight_gamma_mov) < 1e-6:
            return
        self._flashlight_gamma_ref = ref_q
        self._flashlight_gamma_mov = mov_q
        for worker in list(self._active_loaders_ref):
            try:
                worker.set_gamma(ref_q)
            except Exception:
                pass
        for worker in list(self._active_loaders_mov):
            try:
                worker.set_gamma(mov_q)
            except Exception:
                pass
        if self._mode == ViewMode.FLASHLIGHT:
            self._warp_token += 1
            self._composite_cache.clear()
            with self._composite_lock:
                self._pending_composites.clear()
            self._cancel_batched_update()
            self._prefetch_from_views()
            self.update()

    def set_deform_grid_deformed(self, deformed: bool, warp_field=None) -> None:
        self._deform_grid_deformed = deformed
        self._deform_warp_field = warp_field
        self._warp_token += 1
        if self._mode == ViewMode.DEFORM_GRID:
            self._composite_cache.clear()
            with self._composite_lock:
                self._pending_composites.clear()
            self._cancel_batched_update()
            self._prefetch_from_views()
            self.update()

    def set_cursor_pos(self, scene_pos: QPointF) -> None:
        """Update cursor position (in scene coords) for flashlight mode."""
        self._cursor_item_pos = self.mapFromScene(scene_pos)
        if self._mode == ViewMode.FLASHLIGHT:
            self._cancel_batched_update()
            self.update()

    def set_opacity_ref(self, opacity: float) -> None:
        opacity = max(0.0, min(1.0, opacity))
        if abs(opacity - self._opacity_ref) < 1e-3:
            return
        self._opacity_ref = opacity
        self._warp_token += 1
        self._composite_cache.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._cancel_batched_update()
        self._prefetch_from_views()
        self.update()

    def set_opacity_mov(self, opacity: float) -> None:
        opacity = max(0.0, min(1.0, opacity))
        if abs(opacity - self._opacity_mov) < 1e-3:
            return
        self._opacity_mov = opacity
        self._warp_token += 1
        self._composite_cache.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._cancel_batched_update()
        self._prefetch_from_views()
        self.update()

    def set_cell_size(self, cell_size: int) -> None:
        cell_size = max(1, cell_size)
        if cell_size == self._cell_size:
            return
        self._cell_size = cell_size
        self._composite_cache.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._cancel_batched_update()
        self._prefetch_from_views()
        self.update()

    def set_deform_grid_spacing(self, spacing: int) -> None:
        spacing = max(1, int(spacing))
        if spacing == self._deform_grid_spacing:
            return
        self._deform_grid_spacing = spacing
        self._warp_token += 1
        self._composite_cache.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._cancel_batched_update()
        self._prefetch_from_views()
        self.update()

    def set_grid_offset(self, offset_x: int, offset_y: int) -> None:
        if offset_x == self._grid_offset_x and offset_y == self._grid_offset_y:
            return
        self._grid_offset_x = offset_x
        self._grid_offset_y = offset_y
        self._composite_cache.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._cancel_batched_update()
        self._prefetch_from_views()
        self.update()

    def set_mov_translate(self, dx: float, dy: float) -> None:
        """Shift the moving slide by (dx, dy) in level-0 pixels relative to ref.

        Adds the delta to the current _transform_mov translation, recomputes
        _rel_M and flushes the composite cache so the change is visible
        immediately on the next paint.
        """
        current = self._transform_mov
        new_t = QTransform(
            current.m11(), current.m12(),
            current.m21(), current.m22(),
            current.dx() + dx, current.dy() + dy,
        )
        self._transform_mov = new_t
        self._update_rel_transform()
        self._invalidate_warped_moving_cache()
        self._composite_cache.clear()
        with self._composite_lock:
            self._pending_composites.clear()
        self._cancel_batched_update()
        self._prefetch_from_views()
        self.update()

    def get_mov_transform(self) -> "QTransform":
        """Return the current moving-slide transform (for saving position on release)."""
        return self._transform_mov

    def _load_image_comparison_tile(
        self,
        level: int,
        tx: int,
        ty: int,
        *,
        output_shape: Tuple[int, int],
        affine_matrix: Optional[np.ndarray],
        tps_warp_field,
        cached_arr_mov: Optional[np.ndarray],
        raw_gamma: float = 1.0,
    ) -> np.ndarray:
        if not self._requires_patch_based_moving():
            if cached_arr_mov is None:
                raise RuntimeError("Missing moving tile for composite worker")
            patch = self._ensure_patch_shape(cached_arr_mov, output_shape[1], output_shape[0])
            return self._apply_gamma_to_patch(patch, raw_gamma)

        if self._uses_patch_based_moving():
            cache_key = self._warped_moving_cache_key(
                level=level,
                tx=tx,
                ty=ty,
                output_shape=output_shape,
                raw_gamma=raw_gamma,
            )
            cached_patch = self._warped_mov_cache.get(cache_key)  # type: ignore[arg-type]
            if isinstance(cached_patch, np.ndarray):
                return cached_patch

            patch = self._load_warped_moving_patch(
                level,
                tx,
                ty,
                output_shape=output_shape,
                affine_matrix=affine_matrix,
                tps_warp_field=tps_warp_field,
            )
            patch = self._apply_gamma_to_patch(patch, raw_gamma)
            self._warped_mov_cache.put(cache_key, patch)  # type: ignore[arg-type]
            return patch

        if cached_arr_mov is None:
            raise RuntimeError("Missing moving tile for composite worker")
        patch = self._warp_mov_tile(
            cached_arr_mov,
            level,
            tx,
            ty,
            affine_matrix=affine_matrix,
            tps_warp_field=tps_warp_field,
        )
        return self._apply_gamma_to_patch(patch, raw_gamma)

    def _build_jacobian_tile(
        self,
        level: int,
        tx: int,
        ty: int,
        *,
        output_shape: Tuple[int, int],
        warp_field=None,
        base_tile: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build a Jacobian determinant heatmap tile over tissue for the active TPS warp field."""
        out_h, out_w = output_shape
        if out_h <= 0 or out_w <= 0:
            return np.zeros((0, 0, 3), dtype=np.uint8)

        if base_tile is None:
            base_tile = np.full((out_h, out_w, 3), 245, dtype=np.uint8)
        else:
            base_tile = self._ensure_patch_shape(base_tile, out_w, out_h)

        if warp_field is None:
            return base_tile

        scale = max(float(self._downsample(level, self._importer_ref)), 1.0)
        step_px = max(int(round(scale)), 1)
        tile_origin_x = int(round(tx * self._tile_size * scale))
        tile_origin_y = int(round(ty * self._tile_size * scale))
        region_width = max(int(out_w * step_px), 1)
        region_height = max(int(out_h * step_px), 1)

        dvf = warp_field.compute_dense_dvf_region(
            tile_origin_x,
            tile_origin_y,
            region_width,
            region_height,
            step_px=step_px,
        )
        jmap = compute_jacobian_map(dvf, spacing_px=step_px)
        if jmap is None:
            return base_tile
        if jmap.shape[:2] != (out_h, out_w):
            jmap = cv2.resize(jmap.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return build_jacobian_overlay(base_tile, jmap, significance_threshold=0.01)

    @staticmethod
    def _mode_needs_moving_tile(mode: Optional[ViewMode]) -> bool:
        return mode in (
            ViewMode.OVERLAY,
            ViewMode.CHECKERBOARD,
            ViewMode.FLASHLIGHT,
            ViewMode.DEFORM_GRID,
        )

    def _requires_patch_based_moving(self, mode: Optional[ViewMode] = None) -> bool:
        active_mode = self._mode if mode is None else mode
        if not self._mode_needs_moving_tile(active_mode):
            return False
        if active_mode == ViewMode.DEFORM_GRID:
            return self._rel_M is not None
        return self._rel_M is not None or self._tps_warp_field is not None

    def _uses_patch_based_moving(self, mode: Optional[ViewMode] = None) -> bool:
        return self._requires_patch_based_moving(mode)

    def _cache_key(self, *, ref: bool, level: int, tx: int, ty: int) -> Key:
        slide_id = self._slide_id_ref + _OVERLAY_REF_SUFFIX if ref else self._slide_id_mov + _OVERLAY_MOV_SUFFIX
        return (slide_id, level, tx, ty, round(self._raw_gamma_for_mode(ref=ref), 2))

    def _normal_cache_key(self, *, ref: bool, level: int, tx: int, ty: int) -> Key:
        slide_id = self._slide_id_ref if ref else self._slide_id_mov
        return (slide_id, level, tx, ty, round(self._raw_gamma_for_mode(ref=ref), 2))

    @staticmethod
    def _composite_cache_key(level: int, tx: int, ty: int) -> Key:
        return (0, level, tx, ty, 0.0)

    def _warped_moving_cache_key(
        self,
        *,
        level: int,
        tx: int,
        ty: int,
        output_shape: Tuple[int, int],
        raw_gamma: float,
    ) -> tuple:
        out_h, out_w = output_shape
        return (
            "warped_mov",
            self._slide_id_mov,
            self._warp_cache_token,
            level,
            tx,
            ty,
            int(out_h),
            int(out_w),
            round(self._quantize_gamma(raw_gamma), 2),
        )

    def _lookup_cached_raw_tile(self, *, ref: bool, level: int, tx: int, ty: int):
        pix = self._cache.get(self._cache_key(ref=ref, level=level, tx=tx, ty=ty))
        if pix is not None:
            return pix
        return self._cache.get(self._normal_cache_key(ref=ref, level=level, tx=tx, ty=ty))

    def _lookup_cached_raw_tile_array(
        self,
        *,
        ref: bool,
        level: int,
        tx: int,
        ty: int,
    ) -> Optional[np.ndarray]:
        overlay_key = self._cache_key(ref=ref, level=level, tx=tx, ty=ty)
        cached = self._raw_array_cache.get(overlay_key)  # type: ignore[arg-type]
        if isinstance(cached, np.ndarray):
            return cached

        normal_key = self._normal_cache_key(ref=ref, level=level, tx=tx, ty=ty)
        cached = self._raw_array_cache.get(normal_key)  # type: ignore[arg-type]
        if isinstance(cached, np.ndarray):
            self._raw_array_cache.put(overlay_key, cached)  # type: ignore[arg-type]
            return cached

        pix = self._lookup_cached_raw_tile(ref=ref, level=level, tx=tx, ty=ty)
        if pix is None:
            return None
        arr = self._pixmap_to_array(pix)
        self._raw_array_cache.put(overlay_key, arr)  # type: ignore[arg-type]
        return arr

    @staticmethod
    def _cache_tile_to_pixmap(pix) -> Optional[QPixmap]:
        if pix is None:
            return None
        if isinstance(pix, QPixmap):
            return pix
        if isinstance(pix, QImage):
            return QPixmap.fromImage(pix)
        try:
            return QPixmap.fromImage(pix.toImage())
        except Exception:
            return None

    def _find_coarser_raw_tile(
        self,
        *,
        ref: bool,
        level: int,
        tx: int,
        ty: int,
    ) -> Optional[QPixmap]:
        for delta in range(1, 4):
            coarser = level + delta
            if coarser > self._max_level:
                break
            factor = 2 ** delta
            parent_tx = tx // factor
            parent_ty = ty // factor
            parent_pix = self._cache_tile_to_pixmap(
                self._lookup_cached_raw_tile(ref=ref, level=coarser, tx=parent_tx, ty=parent_ty)
            )
            if parent_pix is None:
                continue
            sub_size = self._tile_size // factor
            sub_x = (tx % factor) * sub_size
            sub_y = (ty % factor) * sub_size
            pw, ph = parent_pix.width(), parent_pix.height()
            if sub_x >= pw or sub_y >= ph:
                continue
            crop_w = min(sub_size, pw - sub_x)
            crop_h = min(sub_size, ph - sub_y)
            if crop_w <= 0 or crop_h <= 0:
                continue
            return parent_pix.copy(sub_x, sub_y, crop_w, crop_h)
        return None

    def _get_reference_tile_fallback(self, level: int, tx: int, ty: int) -> Optional[QPixmap]:
        current = self._cache_tile_to_pixmap(
            self._lookup_cached_raw_tile(ref=True, level=level, tx=tx, ty=ty)
        )
        if current is not None:
            return current
        return self._find_coarser_raw_tile(ref=True, level=level, tx=tx, ty=ty)

    @staticmethod
    def _ensure_patch_shape(arr: np.ndarray, width: int, height: int) -> np.ndarray:
        patch = np.asarray(arr)
        if patch.ndim == 2:
            patch = np.repeat(patch[:, :, None], 3, axis=2)
        elif patch.ndim == 3 and patch.shape[2] > 3:
            patch = patch[:, :, :3]
        if patch.ndim != 3 or patch.shape[2] != 3:
            return np.full((height, width, 3), 255, dtype=np.uint8)
        patch = np.ascontiguousarray(patch)
        if patch.shape[0] == height and patch.shape[1] == width:
            return patch
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        copy_h = min(height, patch.shape[0])
        copy_w = min(width, patch.shape[1])
        canvas[:copy_h, :copy_w] = patch[:copy_h, :copy_w]
        return canvas

    def _compute_source_patch_request(
        self,
        level: int,
        tx: int,
        ty: int,
        output_shape: Tuple[int, int],
        *,
        affine_matrix: Optional[np.ndarray] = None,
        tps_warp_field=None,
    ):
        scale = self._downsample(level, self._importer_ref)
        tile_origin_x = int(tx * self._tile_size * scale)
        tile_origin_y = int(ty * self._tile_size * scale)
        mov_width = int(getattr(getattr(self._importer_mov, "metadata", None), "width", self._slide_w))
        mov_height = int(getattr(getattr(self._importer_mov, "metadata", None), "height", self._slide_h))
        out_h, out_w = output_shape
        return compute_moving_source_patch_bounds(
            dest_tile_origin_x=tile_origin_x,
            dest_tile_origin_y=tile_origin_y,
            dest_width_px=out_w,
            dest_height_px=out_h,
            downsample=scale,
            slide_width=mov_width,
            slide_height=mov_height,
            affine_matrix=affine_matrix,
            warp_field=tps_warp_field,
            halo_px=32,
            interpolation_margin_px=2.0 * scale,
            sampling_grid_size=3,
        )

    def _load_moving_source_patch(self, level: int, request) -> np.ndarray:
        arr = self._importer_mov.read_region(
            (request.source_origin_x, request.source_origin_y),
            level,
            (request.source_width_px, request.source_height_px),
        )
        return self._ensure_patch_shape(arr, request.source_width_px, request.source_height_px)

    def _load_warped_moving_patch(
        self,
        level: int,
        tx: int,
        ty: int,
        output_shape: Tuple[int, int],
        *,
        affine_matrix: Optional[np.ndarray] = None,
        tps_warp_field=None,
    ) -> np.ndarray:
        scale = self._downsample(level, self._importer_ref)
        tile_origin_x = int(tx * self._tile_size * scale)
        tile_origin_y = int(ty * self._tile_size * scale)
        request = self._compute_source_patch_request(
            level,
            tx,
            ty,
            output_shape,
            affine_matrix=affine_matrix,
            tps_warp_field=tps_warp_field,
        )
        source_patch = self._load_moving_source_patch(level, request)
        return warp_tile_to_reference(
            source_patch,
            dest_tile_origin_x=tile_origin_x,
            dest_tile_origin_y=tile_origin_y,
            source_patch_origin_x=request.source_origin_x,
            source_patch_origin_y=request.source_origin_y,
            downsample=scale,
            affine_matrix=None if tps_warp_field is not None else affine_matrix,
            warp_field=tps_warp_field,
            output_shape=output_shape,
        )

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_ref_tile_ready(self, level: int, x: int, y: int, img: QImage, gamma_key: float) -> None:
        if self._disposed:
            return
        if img is None:
            return
        img = self._ensure_opaque(img)
        key: Key = (self._slide_id_ref + _OVERLAY_REF_SUFFIX, level, x, y, round(gamma_key, 2))
        self._cache.put(key, img)
        self._raw_array_cache.put(key, self._pixmap_to_array(img))  # type: ignore[arg-type]
        self._composite_cache.pop(self._composite_cache_key(level, x, y), None)
        with self._composite_lock:
            self._pending_composites.discard((level, x, y))
        self._try_submit_composite(level, x, y)

    def _on_mov_tile_ready(self, level: int, x: int, y: int, img: QImage, gamma_key: float) -> None:
        if self._disposed:
            return
        if img is None:
            return
        img = self._ensure_opaque(img)
        key: Key = (self._slide_id_mov + _OVERLAY_MOV_SUFFIX, level, x, y, round(gamma_key, 2))
        self._cache.put(key, img)
        self._raw_array_cache.put(key, self._pixmap_to_array(img))  # type: ignore[arg-type]
        self._composite_cache.pop(self._composite_cache_key(level, x, y), None)
        with self._composite_lock:
            self._pending_composites.discard((level, x, y))
        self._try_submit_composite(level, x, y)

    def _try_submit_composite(self, level: int, tx: int, ty: int) -> None:
        """Submit a CompositeWorker if the raw inputs needed for this mode are cached."""
        if self._disposed:
            return
        # Skip if this tile is for a stale level
        if level != self._level:
            return
        composite_key = (level, tx, ty)
        if self._composite_cache.get(self._composite_cache_key(*composite_key)) is not None:
            return
        with self._composite_lock:
            if composite_key in self._pending_composites:
                return
            self._pending_composites.add(composite_key)

        pix_ref = self._lookup_cached_raw_tile(ref=True, level=level, tx=tx, ty=ty)
        needs_cached_mov = self._mode_needs_moving_tile(self._mode) and not self._requires_patch_based_moving()
        pix_mov = self._lookup_cached_raw_tile(ref=False, level=level, tx=tx, ty=ty) if needs_cached_mov else None
        if pix_ref is None or (needs_cached_mov and pix_mov is None):
            with self._composite_lock:
                self._pending_composites.discard(composite_key)
            return

        arr_ref = self._lookup_cached_raw_tile_array(ref=True, level=level, tx=tx, ty=ty)
        arr_mov = self._lookup_cached_raw_tile_array(ref=False, level=level, tx=tx, ty=ty) if pix_mov is not None else None
        if arr_ref is None or (pix_mov is not None and arr_mov is None):
            with self._composite_lock:
                self._pending_composites.discard(composite_key)
            return
        worker = _CompositeWorker(self, level, tx, ty, arr_ref, arr_mov, arr_ref.shape[:2])
        self._thread_pool.start(worker)

    def _on_composite_ready(self, level: int, tx: int, ty: int,
                            rgb_bytes: bytes, w: int, h: int,
                            mode_value: str, cell_size: int,
                            deform_deformed: bool, warp_token: int) -> None:
        """GUI-thread slot: builds QPixmap from raw bytes and schedules repaint."""
        if self._disposed:
            return
        # Discard stale results: wrong level, mode, cell_size, or deform state
        if level != self._level:
            return
        if mode_value != self._mode.value:
            return
        if cell_size != self._cell_size:
            return
        if mode_value == ViewMode.DEFORM_GRID.value and deform_deformed != self._deform_grid_deformed:
            return
        if warp_token != self._warp_token:
            return
        img = QImage(rgb_bytes, w, h, 3 * w, QImage.Format.Format_RGB888)
        img = img.copy()  # detach from bytes buffer
        pix = QPixmap.fromImage(img)
        key = (level, tx, ty)
        self._composite_cache.put(self._composite_cache_key(level, tx, ty), pix)
        scale = self._downsample(level, self._importer_ref)
        self._queue_batched_update(QRectF(
            tx * self._tile_size * scale,
            ty * self._tile_size * scale,
            self._tile_size * scale,
            self._tile_size * scale,
        ))

    def _apply_pending_level(self) -> None:
        if self._disposed:
            return
        if self._pending_level is not None and self._pending_level != self._level:
            self._level = self._pending_level
            self._pending_level = None
            if self._mode == ViewMode.FLASHLIGHT:
                self._prune_composite_cache(level_center=self._level, radius=3)
            else:
                self._composite_cache.clear()
            with self._composite_lock:
                self._pending_composites.clear()
            # Abort stale tile-loader workers for the old level
            for w in list(self._active_loaders_ref):
                w.abort()
            for w in list(self._active_loaders_mov):
                w.abort()
            self._active_loaders_ref.clear()
            self._active_loaders_mov.clear()
            self._cancel_batched_update()
            self.update()
            # Start loading new-level tiles for the currently visible region
            self._prefetch_from_views()

    def _prune_composite_cache(self, *, level_center: int, radius: int) -> None:
        """Keep only composite tiles near *level_center* to reduce gray transitions."""
        lo = max(0, level_center - radius)
        hi = level_center + radius
        stale_keys = [key for key in self._composite_cache.keys() if key[1] < lo or key[1] > hi]
        for key in stale_keys:
            self._composite_cache.pop(key, None)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prefetch_from_views(self) -> None:
        """Prefetch tiles for all views currently showing this item."""
        if self._disposed:
            return
        scene = self.scene()
        if scene is None:
            return
        for view in scene.views():
            vp = view.viewport()
            if vp is None:
                continue
            try:
                rect_scene = view.mapToScene(vp.rect()).boundingRect()
                self.prefetch_visible(rect_scene)
            except Exception:
                pass

    def prefetch_visible(self, viewport_rect_scene: QRectF) -> None:
        """Pre-load ref+mov tiles for *viewport_rect_scene* at the current level.

        First tries to alias tiles already cached in normal-mode keys into the
        overlay keys (zero-cost — just a cache put of the same QPixmap).
        Only requests tiles that are truly missing from both caches.
        """
        if self._disposed:
            return
        local_rect = self.mapFromScene(viewport_rect_scene).boundingRect()
        margin_px = self._tile_size * self._downsample(self._level, self._importer_ref)
        tiles = self._tiles_in_rect(local_rect.adjusted(-margin_px, -margin_px, margin_px, margin_px))
        if not tiles:
            return

        missing_ref: List[TileCoord] = []
        missing_mov: List[TileCoord] = []
        needs_cached_mov = self._mode_needs_moving_tile(self._mode) and not self._requires_patch_based_moving()
        for level, tx, ty in tiles:
            ref_overlay_key = self._cache_key(ref=True, level=level, tx=tx, ty=ty)
            mov_overlay_key = self._cache_key(ref=False, level=level, tx=tx, ty=ty)

            # --- alias from normal-mode cache if present ---
            if self._cache.get(ref_overlay_key) is None:
                normal_key = self._normal_cache_key(ref=True, level=level, tx=tx, ty=ty)
                existing = self._cache.get(normal_key)
                if existing is not None:
                    self._cache.put(ref_overlay_key, existing)

            if needs_cached_mov and self._cache.get(mov_overlay_key) is None:
                normal_key = self._normal_cache_key(ref=False, level=level, tx=tx, ty=ty)
                existing = self._cache.get(normal_key)
                if existing is not None:
                    self._cache.put(mov_overlay_key, existing)

            # --- still missing? enqueue for loading ---
            if self._cache.get(ref_overlay_key) is None:
                missing_ref.append((level, tx, ty))
            if needs_cached_mov and self._cache.get(mov_overlay_key) is None:
                missing_mov.append((level, tx, ty))

        if missing_ref:
            self._start_loader(missing_ref, ref=True)
        if needs_cached_mov and missing_mov:
            self._start_loader(missing_mov, ref=False)

        # For aliased tiles that are now in cache, immediately submit compositing
        for level, tx, ty in tiles:
            self._try_submit_composite(level, tx, ty)

    def _find_coarser_composite(
        self, level: int, tx: int, ty: int
    ) -> Optional[QPixmap]:
        """Return a cropped sub-tile from a coarser cached composite, or None.

        Searches up to 3 coarser levels.  For each coarser level the tile
        (tx//factor, ty//factor) might already be composited; if so, extract
        the sub-region that corresponds to (level, tx, ty) and return it.
        The caller draws this pixmap scaled into the destination rect.
        """
        for delta in range(1, 4):
            coarser = level + delta
            if coarser > self._max_level:
                break
            factor = 2 ** delta
            parent_tx = tx // factor
            parent_ty = ty // factor
            parent_pix = self._composite_cache.get(self._composite_cache_key(coarser, parent_tx, parent_ty))
            if parent_pix is None:
                continue
            # Sub-region within the parent tile that corresponds to (tx, ty)
            sub_size = self._tile_size // factor
            sub_x = (tx % factor) * sub_size
            sub_y = (ty % factor) * sub_size
            # Guard against out-of-bounds (edge tiles may be smaller)
            pw, ph = parent_pix.width(), parent_pix.height()
            if sub_x >= pw or sub_y >= ph:
                continue
            crop_w = min(sub_size, pw - sub_x)
            crop_h = min(sub_size, ph - sub_y)
            if crop_w <= 0 or crop_h <= 0:
                continue
            return parent_pix.copy(sub_x, sub_y, crop_w, crop_h)
        return None

    def _downsample(self, level: int, importer) -> float:
        try:
            if (
                hasattr(importer, "metadata")
                and importer.metadata
                and level < len(importer.metadata.level_downsamples)
            ):
                return float(importer.metadata.level_downsamples[level])
        except Exception:
            pass
        return float(2 ** level)

    def _warp_mov_tile(
        self,
        arr_mov: np.ndarray,
        level: int,
        tx: int,
        ty: int,
        *,
        affine_matrix: Optional[np.ndarray] = None,
        tps_warp_field=None,
    ) -> np.ndarray:
        """Warp arr_mov so it aligns with the ref tile at (level, tx, ty).

        _rel_M is a 2x3 matrix in ref-item local (level-0) pixel coordinates
        that maps ref-local → mov-local:
            p_mov = _rel_M * [p_ref_x, p_ref_y, 1]^T

        cv2.warpAffine(src, M, dsize) uses inverse mapping:
            dst(x, y) = src(M * [x, y, 1])
        so passing _rel_M directly means: for each ref pixel (x,y), sample
        mov at M*[x,y] — exactly what we want.

        We need to convert M from level-0 space to tile-pixel space:
          ref_level0 = ref_tile_px + u * scale        (u in [0, tile_size))
          mov_level0 = M * ref_level0
          mov_tile_u = (mov_level0 - tile_origin_in_level0) / scale
                     = M * (ref_tile_px + u*scale) / scale  - tx*tile_size
                     = M_linear * u  +  (M * ref_tile_px) / scale  -  [tx, ty] * tile_size

        where M_linear is the 2x2 part of M (unchanged — scale cancels)
        and   translation = (M_full * [tile_px, tile_py, 1]) / scale - [tx, ty] * tile_size
        """
        scale = self._downsample(level, self._importer_ref)
        tile_ox = int(tx * self._tile_size * scale)
        tile_oy = int(ty * self._tile_size * scale)
        out_shape = arr_mov.shape[:2]

        if tps_warp_field is not None:
            return warp_tile_to_reference(
                arr_mov,
                dest_tile_origin_x=tile_ox,
                dest_tile_origin_y=tile_oy,
                source_patch_origin_x=tile_ox,
                source_patch_origin_y=tile_oy,
                downsample=scale,
                warp_field=tps_warp_field,
                output_shape=out_shape,
            )

        rel_M = self._rel_M if affine_matrix is None else affine_matrix
        if rel_M is None:
            return arr_mov

        ts = float(self._tile_size)

        # Tile origin in level-0 pixels
        tile_ox = tx * ts * scale
        tile_oy = ty * ts * scale

        M = rel_M  # 2x3, level-0 space
        m11, m21, dx = M[0, 0], M[0, 1], M[0, 2]
        m12, m22, dy = M[1, 0], M[1, 1], M[1, 2]

        # Map tile origin through M (in level-0 space), then convert to tile-pixel space
        mov_ox_l0 = m11 * tile_ox + m21 * tile_oy + dx
        mov_oy_l0 = m12 * tile_ox + m22 * tile_oy + dy

        # Translation in tile-pixel units
        t_x = mov_ox_l0 / scale - tx * ts
        t_y = mov_oy_l0 / scale - ty * ts

        M_tile = np.array(
            [[m11, m21, t_x],
             [m12, m22, t_y]],
            dtype=np.float64,
        )

        return warp_tile_to_reference(
            arr_mov,
            dest_tile_origin_x=int(tile_ox),
            dest_tile_origin_y=int(tile_oy),
            source_patch_origin_x=int(tile_ox),
            source_patch_origin_y=int(tile_oy),
            downsample=scale,
            affine_matrix=M_tile,
            output_shape=out_shape,
        )

    def _tiles_in_rect(self, rect: QRectF) -> List[TileCoord]:
        scale = self._downsample(self._level, self._importer_ref)
        ts = self._tile_size * scale
        left   = int(rect.left()   // ts)
        right  = int(rect.right()  // ts)
        top    = int(rect.top()    // ts)
        bottom = int(rect.bottom() // ts)
        max_tx = int(max(0, (self._slide_w - 1) // ts))
        max_ty = int(max(0, (self._slide_h - 1) // ts))
        coords: List[TileCoord] = []
        for ty in range(top, bottom + 1):
            if ty < 0 or ty > max_ty:
                continue
            for tx in range(left, right + 1):
                if 0 <= tx <= max_tx:
                    coords.append((self._level, tx, ty))
        return coords

    def _start_loader(self, requests: List[TileCoord], *, ref: bool) -> None:
        importer = self._importer_ref if ref else self._importer_mov
        active_set = self._active_loaders_ref if ref else self._active_loaders_mov
        slide_id = (
            self._slide_id_ref + _OVERLAY_REF_SUFFIX
            if ref
            else self._slide_id_mov + _OVERLAY_MOV_SUFFIX
        )
        slot = self._on_ref_tile_ready if ref else self._on_mov_tile_ready

        # All requests are for self._level; if an existing worker is already
        # loading that level, just enqueue the missing tiles into it.
        current_level = self._level
        for w in list(active_set):
            if getattr(w, '_requests', None) is not None:
                # Check level of first request in worker
                try:
                    first_lvl = w._requests[0][0] if w._requests else current_level
                except Exception:
                    first_lvl = current_level
                if first_lvl == current_level:
                    w.set_gamma(self._raw_gamma_for_mode(ref=ref))
                    w.enqueue(requests, prioritize=True)
                    return
                else:
                    # Stale worker for old level — abort it
                    w.abort()
                    active_set.discard(w)

        worker = TileLoaderWorker(
            importer, requests, self._cache,
            slide_id=slide_id,
            gamma=self._raw_gamma_for_mode(ref=ref),
            tile_size=self._tile_size,
        )
        worker.tileReady.connect(slot)
        worker.finished.connect(lambda: active_set.discard(worker))
        active_set.add(worker)
        worker.start()

    @staticmethod
    def _ensure_opaque(img: QImage) -> QImage:
        if img.hasAlphaChannel():
            opaque = QImage(img.size(), QImage.Format.Format_RGB888)
            opaque.fill(Qt.GlobalColor.white)
            p = QPainter(opaque)
            p.drawImage(0, 0, img)
            p.end()
            return opaque
        return img

    @staticmethod
    def _pixmap_to_array(pix) -> np.ndarray:
        """Convert QPixmap or QImage to H×W×3 uint8 numpy array."""
        if isinstance(pix, QPixmap):
            img = pix.toImage()
        elif isinstance(pix, QImage):
            img = pix
        else:
            # Fallback: try toImage() duck-typing
            img = pix.toImage()
        img = img.convertToFormat(QImage.Format.Format_RGB888)
        h, w = img.height(), img.width()
        ptr = img.bits()
        ptr.setsize(h * w * 3)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 3)).copy()
        return arr

    @staticmethod
    def _array_to_pixmap(arr: np.ndarray) -> QPixmap:
        """Convert H×W×3 uint8 numpy array to QPixmap."""
        h, w = arr.shape[:2]
        buf: bytes = arr.tobytes(order="C")
        img = QImage(buf, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(img)
