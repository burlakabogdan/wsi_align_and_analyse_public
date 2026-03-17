from __future__ import annotations


from typing import Dict, List, Set, Tuple, Optional
import json  # for coords_json parsing
import msgpack  # for MessagePack decoding
# from wsi_align_and_analyse.logging import get_logger
import logging

from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QThreadPool, pyqtSignal, QTimer, QSettings
from PyQt6.QtGui import QTransform, QMovie, QColor, QPen, QBrush
from PyQt6.QtWidgets import (
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QApplication,
    QGraphicsPathItem,
    QMenu,
    QMessageBox,
)
import time
#from wsi_align_and_analyse.utils.profiler_decorator import profile_function

# Removed unused database imports to prevent unintended session creation.
from wsi_align_and_analyse.wsi.importer import WSIImporter
from wsi_align_and_analyse.wsi.wsi_loader import WsiLoaderWorker
from .tile_cache import TileCache
from .tile_item import TileItem
from .tile_loader import TileLoaderWorker
from .view_mode import ViewMode
from .overlay_tile_item import OverlayTileItem
from .annotation_item import AnnotationItem
from .detection_item import DetectionItem
from .feature_item import FeatureItem, ClassFeatureGroup
from .feature_loader_worker import FeatureLoaderWorker
from ..logic.progress import ProgressReporter
from ..logic.feature_cache_manager import FeatureCacheManager
from ..logic.warp_field import TPSWarpField
from ..logic.wsi_metadata import merge_slide_metadata, resolve_slide_metadata
from ..app_settings import (
    APP_SETTINGS_APPLICATION,
    APP_SETTINGS_ORGANIZATION,
    read_feature_cache_dir,
)

log= logging.getLogger(__name__)


def _format_channel_list(channels) -> str:
    names: list[str] = []
    if not isinstance(channels, list):
        return "-"
    for channel in channels:
        if isinstance(channel, str):
            text = channel.strip()
            if text:
                names.append(text)
        elif isinstance(channel, dict):
            value = channel.get("name") or channel.get("label") or channel.get("id")
            if value is not None:
                text = str(value).strip()
                if text:
                    names.append(text)
    return ", ".join(names) if names else "-"


def _normalize_pixel_size_um(value, unit=None) -> float | None:
    try:
        numeric = float(value)
    except Exception:
        return None
    if numeric <= 0:
        return None

    unit_text = str(unit or "").strip().lower()
    if unit_text in {"um", "µm", "μm", "micrometer", "micrometers", "micron", "microns"}:
        return numeric
    if unit_text in {"nm", "nanometer", "nanometers"}:
        return numeric / 1000.0
    if unit_text in {"mm", "millimeter", "millimeters"}:
        return numeric * 1000.0
    if unit_text in {"cm", "centimeter", "centimeters"}:
        return numeric * 10000.0
    if unit_text in {"m", "meter", "meters"}:
        return numeric * 1_000_000.0
    if numeric < 1e-3:
        return numeric * 1_000_000.0
    return numeric


def _metadata_map(metadata) -> dict:
    add = getattr(metadata, "additional_metadata", None)
    if isinstance(add, dict):
        return add
    extras = getattr(metadata, "extras", None)
    return extras if isinstance(extras, dict) else {}


def _resolve_pixel_size(metadata) -> tuple[float | None, float | None]:
    px = _normalize_pixel_size_um(getattr(metadata, "pixel_size_x", 0.0))
    py = _normalize_pixel_size_um(getattr(metadata, "pixel_size_y", 0.0))
    if px is not None and py is not None:
        return px, py

    add = _metadata_map(metadata)
    try:
        px_add = _normalize_pixel_size_um(add.get("pixel_size_x", 0.0))
    except Exception:
        px_add = None
    try:
        py_add = _normalize_pixel_size_um(add.get("pixel_size_y", 0.0))
    except Exception:
        py_add = None
    if px_add is not None and py_add is not None:
        return px_add, py_add

    pixel_cal = add.get("pixelCalibration") if isinstance(add, dict) else None
    if isinstance(pixel_cal, dict):
        pw = pixel_cal.get("pixelWidth") or {}
        ph = pixel_cal.get("pixelHeight") or {}
        px = _normalize_pixel_size_um((pw or {}).get("value", 0.0), (pw or {}).get("unit"))
        py = _normalize_pixel_size_um((ph or {}).get("value", 0.0), (ph or {}).get("unit"))
        if px is not None and py is not None:
            return px, py

    return None, None


class SlideViewer(QGraphicsView):
    """A viewer to display one or more slides, with zoom/pan support."""

    wsi_position_reported = pyqtSignal(int, float, float)  # wsi_id, pos_x, pos_y
    metadata_available = pyqtSignal(int, object)  # wsi_id, WSIMetadata
    slide_actually_loaded = pyqtSignal(int, str)  # wsi_id, filename - emitted after slide loads in viewer
    all_slides_loaded = pyqtSignal()  # emitted when all pending slides have finished loading
    features_loading_started = pyqtSignal(int)  # wsi_id - emitted when feature loading starts
    features_loading_finished = pyqtSignal()  # emitted when all features have finished loading
    _GAMMA_STEP = 0.05

    def __init__(self, parent=None, project_manager=None, progress_widget=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

        # Ensure any area outside loaded tiles is shown as white (not black)
        self.setBackgroundBrush(Qt.GlobalColor.white)
        self._scene.setBackgroundBrush(Qt.GlobalColor.white)
        
        # Optimization: Disable BSP tree index for large item counts.
        # This prevents costly index rebuilding when toggling visibility of thousands of items.
        self._scene.setItemIndexMethod(QGraphicsScene.ItemIndexMethod.NoIndex)

        # Load performance settings
        settings = QSettings(APP_SETTINGS_ORGANIZATION, APP_SETTINGS_APPLICATION)
        cache_size = int(settings.value("performance/tile_cache_size", 2048))
        memory_limit = int(settings.value("performance/memory_limit_mb", 1024)) * 1024 * 1024 # MB to bytes

        raw_cache_tiles = max(128, int(cache_size * 0.6))
        preview_cache_tiles = max(8, min(64, int(cache_size * 0.05) or 8))
        overlay_composite_cache_tiles = max(64, cache_size - raw_cache_tiles - preview_cache_tiles)

        raw_cache_bytes = max(64 * 1024 * 1024, int(memory_limit * 0.6))
        preview_cache_bytes = max(8 * 1024 * 1024, int(memory_limit * 0.05))
        overlay_composite_cache_bytes = max(
            32 * 1024 * 1024,
            memory_limit - raw_cache_bytes - preview_cache_bytes,
        )

        self._raw_tile_cache = TileCache(max_tiles=raw_cache_tiles, max_bytes=raw_cache_bytes)
        self._preview_cache = TileCache(max_tiles=preview_cache_tiles, max_bytes=preview_cache_bytes)
        self._overlay_composite_cache = TileCache(
            max_tiles=overlay_composite_cache_tiles,
            max_bytes=overlay_composite_cache_bytes,
        )
        # Backward-compatible alias for existing code/tests; the viewer now keeps
        # dedicated caches for raw tiles, previews, and overlay composites.
        self._tile_cache = self._raw_tile_cache
        self._slides: Dict[int, TileItem] = {}  # Map WSI ID to TileItem
        self._slide_order: List[int] = []
        self._slide_locks: Dict[int, bool] = {}
        self._gamma: Dict[int, float] = {}  # Per-WSI gamma values (1.0 = neutral)
        self._loading_paths: Dict[str, int] = {}  # Map path to WSI ID
        self._pending_annotations: Dict[int, List[str]] = {}
        self._pending_detections: Dict[int, List[dict]] = {}
        self._pending_features: Dict[int, List[dict]] = {}
        # Positions loaded from DB (pos_x,pos_y) keyed by WSI id
        self._initial_positions: Dict[int, Tuple[float, float]] = {}
        # Affine transforms loaded from DB (m00..m12) keyed by WSI id
        self._initial_transforms: Dict[int, Tuple[float, float, float, float, float, float]] = {}
        self.thread_pool = QThreadPool.globalInstance()
        # Try to use a reasonable number of threads
        self.thread_pool.setMaxThreadCount(max(1, self.thread_pool.maxThreadCount() // 2))

        # Queue for batched feature creation per WSI id
        self._feature_queues: Dict[int, List] = {}
        # Map WSI ID to class visibility dict {class_name: bool}
        self._class_visibility_map: Dict[int, Dict[str, bool]] = {}
        self._feature_group_owners: Dict[ClassFeatureGroup, Tuple[int, str]] = {}
        self._selected_feature_outline: Optional[QGraphicsPathItem] = None
        self._selected_feature_key: Optional[Tuple[int, str, int]] = None
        # Map WSI ID -> donor WSI IDs that transferred features into it.
        self._transfer_source_wsi_ids: Dict[int, Set[int]] = {}
        # Map WSI ID -> bool marker that this WSI contains transferred features.
        self._has_transferred_features: Dict[int, bool] = {}
        
        # Async feature loading support
        self.project_manager = project_manager  # Reference for loading features
        self._pending_feature_loads: Dict[int, dict] = {}  # wsi_id -> transform params
        self._feature_loading_wsis: set = set()  # Track WSIs currently loading features
        self._progress_widget = progress_widget  # Progress bar in status bar
        self._current_progress_reporter = None  # Active ProgressReporter for feature loading
        
        # Performance measurement for batch loading
        self._batch_start_times: Dict[int, float] = {}

        # Per-WSI state for batched class-group creation.
        # IMPORTANT: this must be keyed by WSI id because feature workers can
        # finish concurrently for multiple slides.
        self._pending_class_groups_v2: Dict[int, List[Tuple[str, List[dict]]]] = {}
        self._pending_class_groups_v3: Dict[int, List[Tuple[str, dict]]] = {}
        self._pending_class_parent_tiles: Dict[int, TileItem] = {}
        self._pending_class_start_times: Dict[int, float] = {}
        
        # Initialize feature cache manager
        cache_dir = read_feature_cache_dir(settings)
        
        # Get project GUID (preferred) and numeric ID (fallback)
        # Using GUID as the cache discriminator ensures a fresh cache directory
        # each time the project is re-migrated (new GUID -> new cache folder).
        project_id = None
        project_guid = None
        if project_manager:
            # Try to get GUID from DatabaseManager first
            if hasattr(project_manager, '_db_manager') and project_manager._db_manager:
                project_guid = project_manager._db_manager.current_project_guid
            # Also try current_project.guid as a secondary option
            if not project_guid and project_manager.current_project:
                project_guid = getattr(project_manager.current_project, 'guid', None)
            # Numeric ID as fallback for legacy lookup
            if project_manager.current_project:
                project_id = project_manager.current_project.id
            else:
                last_project_id = settings.value("last_project_id", None, type=int)
                if last_project_id:
                    project_id = last_project_id
                else:
                    projects = project_manager.get_all_projects()
                    if projects:
                        project_id = projects[0].id
        
        self.feature_cache_manager = FeatureCacheManager(
            cache_dir, project_id, max_memory_items=5, project_guid=project_guid
        )
        
        # Connect cache manager to project manager for cache invalidation
        if self.project_manager:
            self.project_manager.feature_cache_manager = self.feature_cache_manager

        # Batch size: tune based on performance (300 -> 2500 for high-count slides)
        self._FEATURE_BATCH_SIZE = 2500

        # Visual QA mode state
        self._view_mode: ViewMode = ViewMode.NORMAL
        self._overlay_item: Optional[OverlayTileItem] = None
        # Params for overlay/checkerboard rendering
        self._vqa_opacity_ref: float = 1.0
        self._vqa_opacity_mov: float = 1.0
        self._vqa_cell_size: int = 256
        self._vqa_deform_grid_spacing: int = 256
        self._vqa_grid_offset_x: int = 0
        self._vqa_grid_offset_y: int = 0
        self._vqa_flashlight_radius: int = 200
        self._vqa_deform_grid_deformed: bool = False
        self._vqa_deform_warp_field = None
        self._tps_warp_fields: Dict[Tuple[int, int], TPSWarpField] = {}
        self._vqa_feature_wsi_id: Optional[int] = None
        self._vqa_feature_state_key: Optional[tuple] = None

        # Enable mouse tracking so mouseMoveEvent fires without click held down
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

        self._rotating_item: Optional[TileItem] = None
        self._last_mouse_pos = QPointF()

        # Custom drag handling
        self._is_dragging_items = False
        self._drag_start_pos = QPointF()
        self._dragged_items_start_pos: Dict[TileItem, QPointF] = {}

        # Overlay drag: move mov slide relative to ref
        self._is_dragging_overlay = False
        self._overlay_drag_scene_start = QPointF()

        # Track cumulative manual rotation per WSI
        self._turn_degrees: Dict[int, float] = {}

        # Overlay label for active slide name
        self.active_slide_label = QLabel(self)
        self.active_slide_label.setStyleSheet(
            "QLabel { background-color: rgba(0, 0, 0, 150); color: white; padding: 5px; border-radius: 5px; font-weight: bold; }"
        )
        self.active_slide_label.hide()
        self._active_slide_id: Optional[int] = None

        # Metadata icon in bottom-right corner
        self.metadata_icon = QLabel(self)
        self.metadata_icon.setText("ℹ")  # Info symbol
        self.metadata_icon.setStyleSheet(
            "QLabel { background-color: rgba(255, 255, 255, 200); color: #2196F3; "
            "padding: 8px; border-radius: 20px; font-size: 18px; font-weight: bold; }"
        )
        self.metadata_icon.setFixedSize(40, 40)
        self.metadata_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.metadata_icon.setToolTip("No metadata available")
        # Enable mouse tracking for tooltip to work
        self.metadata_icon.setMouseTracking(True)
        # Set cursor to pointing hand to indicate it's interactive
        from PyQt6.QtGui import QCursor
        self.metadata_icon.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.metadata_icon.hide()
        
        # Store metadata per WSI
        self._metadata_storage: Dict[int, object] = {}

        # Loading Overlay
        self.loading_overlay = QLabel(self)
        self.loading_overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_overlay.setStyleSheet(
            "QLabel { background-color: rgba(255, 255, 255, 220); color: #333; font-size: 24px; font-weight: bold; }"
        )
        self.loading_overlay.hide()
        self._loading_timer = QTimer(self)
        self._loading_timer.timeout.connect(self._update_loading_text)
        self._loading_dots = 0

    def set_slides(self, slide_data: List[Dict]) -> None:
        """Set the slides to be displayed in the viewer asynchronously."""
        # Use .union() for Python 3.9 scanner friendliness (runtime `|` is valid but flagged)
        #print("SlideViewer.set_slides called, len =", len(slide_data))
        self._slide_order = [int(wsi["id"]) for wsi in slide_data]
        current_ids = set(self._slides.keys()).union(self._loading_paths.values())
        new_ids = {wsi["id"] for wsi in slide_data}

        ids_to_remove = current_ids - new_ids
        for wsi_id in ids_to_remove:
            self._forget_wsi_class_groups(wsi_id)
            self._clear_pending_class_batches(wsi_id)
            if wsi_id in self._slides:
                self._scene.removeItem(self._slides.pop(wsi_id))
                self._slide_locks.pop(wsi_id, None)
                self._gamma.pop(wsi_id, None)
                self._pending_annotations.pop(wsi_id, None)
                self._metadata_storage.pop(wsi_id, None)
                log.info(f"Removed slide {wsi_id} from viewer.")

            self._transfer_source_wsi_ids.pop(wsi_id, None)
            self._has_transferred_features.pop(wsi_id, None)

            # Find path by value (wsi_id) to remove from loading dict
            path_to_remove = next((path for path, id_ in self._loading_paths.items() if id_ == wsi_id), None)
            if path_to_remove:
                del self._loading_paths[path_to_remove]
                log.info(f"A slide ({wsi_id}) was removed before it finished loading.")
        
        # Update metadata tooltip after removals
        if ids_to_remove:
            self._update_metadata_tooltip()
            if self._view_mode != ViewMode.NORMAL:
                if len(new_ids) < 2:
                    # Keep the requested VQA mode across transient empty refreshes.
                    # The overlay cannot exist with fewer than 2 slides, but the mode
                    # should be restored automatically once the pair finishes reloading.
                    self._dispose_overlay_item()
                    for tile in self._slides.values():
                        tile.setVisible(True)
                    self._arrange_slides(preserve_view=True)
                else:
                    self._rebuild_overlay_item()

        # ------------------------------------------------------------------
        # Update feature visibility / coordinate mode for already loaded slides
        # ------------------------------------------------------------------

        for wsi in slide_data:
            wsi_id = wsi["id"]
            if wsi_id not in self._slides:
                # Will be processed in addition block below
                continue

            # Keep lock state in sync for already loaded slides.
            # Without this, DB lock changes (e.g. after manual alignment save)
            # only take effect after the slide is unloaded/reloaded.
            self.set_slide_lock_status(wsi_id, bool(wsi.get("is_locked", False)))

            # Keep gamma in sync for already loaded slides (e.g. on project reload).
            gamma_data = self._normalize_gamma(wsi.get("gamma", self._gamma.get(wsi_id, 1.0)))
            if abs(self._gamma.get(wsi_id, 1.0) - gamma_data) > 1e-6:
                self._gamma[wsi_id] = gamma_data
                self._slides[wsi_id].set_gamma(gamma_data)

            features_packed = wsi.get("features_packed")
            show_features = wsi.get("show_features", True)
            coords_mode = wsi.get("coords_mode", "original")
            
            # Update class visibility map
            self._class_visibility_map[wsi_id] = wsi.get("class_visibility", {})
            self._transfer_source_wsi_ids[wsi_id] = self._normalize_transfer_source_wsi_ids(
                wsi.get("transfer_source_wsi_ids")
            )
            self._has_transferred_features[wsi_id] = self._normalize_bool(
                wsi.get("has_transferred_features", bool(self._transfer_source_wsi_ids[wsi_id]))
            )

            # Remove existing features if they should be hidden OR if we are about to recreate them (coords_mode change)
            tile = self._slides[wsi_id]
            for child in list(tile.childItems()):
                if isinstance(child, ClassFeatureGroup):
                    self._forget_class_feature_group(child)
                    self._scene.removeItem(child)
                elif type(child).__name__ == "FeatureItem":
                    self._scene.removeItem(child)

            if not show_features:
                # Features hidden - clear queue
                self._pending_features[wsi_id] = []
                continue

            if features_packed is None:
                # Features needed but not packed -> trigger async load
                # Ensure we have transform params
                self._pending_feature_loads[wsi_id] = {
                    "coords_mode": coords_mode,
                    "m00": wsi.get("m00", 1.0),
                    "m01": wsi.get("m01", 0.0),
                    "m02": wsi.get("m02", 0.0),
                    "m10": wsi.get("m10", 0.0),
                    "m11": wsi.get("m11", 1.0),
                    "m12": wsi.get("m12", 0.0),
                }
                self._start_async_feature_loading(wsi_id)
                continue

            # Recreate features according to current mode
            if isinstance(features_packed, (bytes, bytearray)):
                feats = [msgpack.unpackb(features_packed, raw=False)]
            elif isinstance(features_packed, list):
                feats = [msgpack.unpackb(b, raw=False) for b in features_packed]
            else:
                log.warning("Unsupported features_packed format: %s", type(features_packed))
                feats = []

            if coords_mode == "aligned":
                m00 = wsi.get("m00", 1.0)
                m01 = wsi.get("m01", 0.0)
                m02 = wsi.get("m02", 0.0)
                m10 = wsi.get("m10", 0.0)
                m11 = wsi.get("m11", 1.0)
                m12 = wsi.get("m12", 0.0)

                def _transform(pt: tuple[float, float]):
                    x, y = pt
                    return (
                        m00 * x + m01 * y + m02,
                        m10 * x + m11 * y + m12,
                    )

                for f in feats:
                    if "coords" in f:
                        f["coords"] = [_transform(p) for p in f["coords"]]

            # Queue for batched creation under existing tile
            self._feature_queues[wsi_id] = feats
            self._start_feature_batch_loading(wsi_id, tile)

        slides_to_add = [wsi for wsi in slide_data if wsi["id"] not in current_ids]
        
        if slides_to_add:
            self._show_loading_overlay()

        for wsi in slides_to_add:
            if wsi["path"] in self._loading_paths:
                log.warning(f"Slide is already being loaded: {wsi['path']}")
                continue

            wsi_id = wsi["id"]
            self._loading_paths[wsi["path"]] = wsi_id
            # Default to unlocked if key absent
            self._slide_locks[wsi_id] = wsi.get("is_locked", False)
            self._gamma[wsi_id] = self._normalize_gamma(wsi.get("gamma", 1.0))
            self._pending_annotations[wsi_id] = wsi.get("annotations", [])
            self._pending_detections[wsi_id] = wsi.get("detections", [])
            features_packed = wsi.get("features_packed")
            show_features = wsi.get("show_features", True)
            coords_mode = wsi.get("coords_mode", "original")
            
            # Update class visibility map
            self._class_visibility_map[wsi_id] = wsi.get("class_visibility", {})
            self._transfer_source_wsi_ids[wsi_id] = self._normalize_transfer_source_wsi_ids(
                wsi.get("transfer_source_wsi_ids")
            )
            self._has_transferred_features[wsi_id] = self._normalize_bool(
                wsi.get("has_transferred_features", bool(self._transfer_source_wsi_ids[wsi_id]))
            )

            if features_packed is not None and show_features:
                # Support both legacy single-blob and new list-of-blobs formats
                if isinstance(features_packed, (bytes, bytearray)):
                    feats = [msgpack.unpackb(features_packed, raw=False)]
                elif isinstance(features_packed, list):
                    feats = [msgpack.unpackb(b, raw=False) for b in features_packed]
                else:
                    log.warning("Unsupported features_packed format: %s", type(features_packed))
                    feats = []

                # Apply affine transform if coords_mode == 'aligned'
                if coords_mode == "aligned":
                    m00 = wsi.get("m00", 1.0)
                    m01 = wsi.get("m01", 0.0)
                    m02 = wsi.get("m02", 0.0)
                    m10 = wsi.get("m10", 0.0)
                    m11 = wsi.get("m11", 1.0)
                    m12 = wsi.get("m12", 0.0)

                    def _transform(pt: tuple[float, float]):
                        x, y = pt
                        return (
                            m00 * x + m01 * y + m02,
                            m10 * x + m11 * y + m12,
                        )

                    for f in feats:
                        if "coords" in f:
                            f["coords"] = [_transform(p) for p in f["coords"]]

                self._pending_features[wsi_id] = feats
            elif features_packed is None and show_features:
                # NEW: Features not packed yet - will load async after slide loads
                # Store transform params for later use
                self._pending_feature_loads[wsi_id] = {
                    "coords_mode": coords_mode,
                    "m00": wsi.get("m00", 1.0),
                    "m01": wsi.get("m01", 0.0),
                    "m02": wsi.get("m02", 0.0),
                    "m10": wsi.get("m10", 0.0),
                    "m11": wsi.get("m11", 1.0),
                    "m12": wsi.get("m12", 0.0),
                }
                self._pending_features[wsi_id] = []
            else:
                # Features should be hidden: clear any existing ones and ensure queue empty
                self._pending_features[wsi_id] = []
                tile = self._slides.get(wsi_id)
                if tile is not None:
                    # Remove existing FeatureItems under this tile
                    for child in list(tile.childItems()):
                        if isinstance(child, ClassFeatureGroup):
                            self._forget_class_feature_group(child)
                            self._scene.removeItem(child)
                        # We cannot import FeatureItem easily without circular dep; rely on type name
                        elif type(child).__name__ == "FeatureItem":
                            self._scene.removeItem(child)
            # Remember any saved position/transform so we can apply it once the slide loads
            self._initial_positions[wsi_id] = (
                wsi.get("pos_x", 0.0),
                wsi.get("pos_y", 0.0),
            )
            self._initial_transforms[wsi_id] = (
                wsi.get("m00", 1.0),
                wsi.get("m01", 0.0),
                wsi.get("m02", 0.0),
                wsi.get("m10", 0.0),
                wsi.get("m11", 1.0),
                wsi.get("m12", 0.0),
            )
            worker = WsiLoaderWorker(wsi["path"])

            # Connect signals from the worker's signals object
            worker.signals.slide_loaded.connect(self._on_slide_loaded)
            worker.signals.error.connect(self._on_slide_load_error)
            worker.signals.finished.connect(lambda p=wsi["path"]: self._on_load_finished(p))
            #print("SlideViewer: starting worker for", wsi["path"])
            self.thread_pool.start(worker)
            log.info(f"Started loading task for: {wsi['path']} (ID: {wsi_id})")

        if not new_ids:
            self.clear_slides()
        else:
            self._arrange_slides()

    def _on_slide_loaded(self, importer: WSIImporter, dimensions: Tuple[int, int], file_path: str) -> None:
        """Handle the successful loading of a slide."""
        #print("GUI slot: slide_loaded, path =", file_path, "importer =", type(importer))
        if file_path not in self._loading_paths:
            log.warning(f"Slide {file_path} loaded but is no longer requested. Discarding.")
            return

        wsi_id = self._loading_paths[file_path]
        log.info(f"Slide loaded, adding to scene: {file_path} (ID: {wsi_id})")

        # Choose an initial pyramid level such that one tile roughly fits the
        # current view size (simple heuristic: pick the **coarsest** level).
        init_level = 0
        if importer.metadata and importer.metadata.level_downsamples:
            init_level = len(importer.metadata.level_downsamples) - 1
        new_tile = TileItem(
            importer,
            self._raw_tile_cache,
            dimensions,
            preview_cache=self._preview_cache,
            slide_id=wsi_id,
            level=init_level,
            has_background=True,
        )
        new_tile.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, not self._slide_locks.get(wsi_id, False))
        
        # Apply stored gamma
        if wsi_id in self._gamma:
            new_tile.set_gamma(self._gamma[wsi_id])

        self._scene.addItem(new_tile)
        self._slides[wsi_id] = new_tile

        # Connect the tile request signal to the handler
        new_tile.tileRequested.connect(self._request_tile)

        # Add annotations as children of the tile_item
        if wsi_id in self._pending_annotations:
            for geojson_str in self._pending_annotations[wsi_id]:
                annotation_item = AnnotationItem(geojson_str, parent=new_tile)
            del self._pending_annotations[wsi_id]  # Clean up

        det_total = len(self._pending_detections.get(wsi_id, []))
        # print(f"Adding {det_total} detection items for WSI {wsi_id}")

        # Add detections
        level_ds = 1.0
        try:
            if importer.metadata and importer.metadata.level_downsamples:
                level_ds = float(importer.metadata.level_downsamples[init_level])
        except Exception:
            pass  # keep default 1.0

        for det in self._pending_detections.pop(wsi_id, []):
            adj_det = det.copy()
            DetectionItem(adj_det, parent=new_tile)

        # Store feature blobs for batched creation to keep UI responsive
        self._feature_queues[wsi_id] = self._pending_features.pop(wsi_id, [])
        if self._feature_queues[wsi_id]:
            self._start_feature_batch_loading(wsi_id, new_tile)

        # Apply any stored position (e.g., from DB)
        if wsi_id in self._initial_positions:
            pos_x, pos_y = self._initial_positions.pop(wsi_id)
            new_tile.setPos(pos_x, pos_y)

        # Apply any stored affine transform
        if wsi_id in self._initial_transforms:
            m00, m01, m02, m10, m11, m12 = self._initial_transforms.pop(wsi_id)
            transform = QTransform(m00, m10, m01, m11, m02, m12)
            new_tile.setTransform(transform)
        if self._view_mode == ViewMode.NORMAL:
            self._arrange_slides()
        elif len(self._slides) >= 2:
            self._rebuild_overlay_item()
        else:
            self._arrange_slides()

        # Notify listeners (e.g., GUI panel) that metadata for this slide is available
        resolved_meta = importer.metadata
        if self.project_manager is not None:
            try:
                fallback_meta, fallback_source = resolve_slide_metadata(
                    session=self.project_manager.db,
                    wsi_id=wsi_id,
                    wsi_path=file_path,
                )
                resolved_meta = merge_slide_metadata(importer.metadata, fallback_meta)
                if resolved_meta is not None and fallback_source and fallback_source != "unknown":
                    add = dict(getattr(resolved_meta, "additional_metadata", {}) or {})
                    add.setdefault("metadata_source", fallback_source)
                    resolved_meta.additional_metadata = add
            except Exception:
                log.debug("Failed to resolve merged metadata for viewer slide %s", wsi_id, exc_info=True)

        if resolved_meta is not None:
            self._metadata_storage[wsi_id] = resolved_meta
            self._update_metadata_tooltip()
            self.metadata_available.emit(wsi_id, resolved_meta)
        
        # Emit signal that slide is now actually loaded in viewer
        import os
        filename = os.path.basename(file_path)
        self.slide_actually_loaded.emit(wsi_id, filename)
        
        # Prefetch tiles currently visible in the viewport first so slide open
        # fills what the user can actually see before backfilling the rest.
        try:
            visible_scene = self.mapToScene(self.viewport().rect()).boundingRect()
            new_tile.prefetch_visible(visible_scene)
        except Exception:
            new_tile.prefetch_initial_level()
        
        # NEW: Start async feature loading if needed
        if wsi_id in self._pending_feature_loads:
            log.info(f"Starting async feature loading for WSI {wsi_id}")
            self._start_async_feature_loading(wsi_id)
        
        # Hide loading overlay after a short delay to allow tiles to render
        QTimer.singleShot(1500, self._hide_loading_overlay)

    def _request_tile(self, importer: WSIImporter, level: int, x: int, y: int, tile_item: TileItem):
        """Create and run a worker to load a single tile."""
        worker = TileLoaderWorker(importer, level, x, y)
        worker.signals.tileReady.connect(tile_item._on_tile_ready)
        self.thread_pool.start(worker)

    def _on_slide_load_error(self, message: str, file_path: str) -> None:
        """Handle a slide loading error."""
        log.error(f"Error loading slide {file_path}: {message}")
        # No need to remove from _loading_paths here, _on_load_finished will handle it
        self._hide_loading_overlay()

    def _on_load_finished(self, file_path: str) -> None:
        """Cleans up the loading path reference once finished, regardless of outcome."""
        if file_path in self._loading_paths:
            del self._loading_paths[file_path]
            log.info(f"Finished loading task for: {file_path}")
            
            # Emit signal when all slides have finished loading
            if not self._loading_paths:
                self.all_slides_loaded.emit()
                
                # If no features are being loaded, emit features_loading_finished too
                if not self._feature_loading_wsis:
                    self.features_loading_finished.emit()

    def _position_new_slide(self, new_slide_item: TileItem):
        """Positions a new slide to the right of existing slides."""
        x_offset = 0
        if len(self._slides) > 1:  # If other slides exist
            max_x = 0
            for slide in self._slides.values():
                if slide is not new_slide_item:
                    item_rect = slide.mapToScene(slide.boundingRect()).boundingRect()
                    if item_rect.right() > max_x:
                        max_x = item_rect.right()
            x_offset = max_x + 50  # 50 pixels padding

        new_slide_item.setPos(x_offset, 0)

    def _capture_view_state(self) -> dict:
        """Capture the current viewport transform and center in scene coordinates."""
        state = {"transform": QTransform(self.transform())}
        viewport = self.viewport()
        if viewport is not None:
            state["center_scene"] = self.mapToScene(viewport.rect().center())
        return state

    def _restore_view_state(self, state: Optional[dict]) -> None:
        """Restore the viewport transform and center captured earlier."""
        if not state:
            return
        transform = state.get("transform")
        if isinstance(transform, QTransform):
            self.setTransform(QTransform(transform))
        center_scene = state.get("center_scene")
        if isinstance(center_scene, QPointF):
            self.centerOn(center_scene)

    def _set_scene_rect_fit_view(self, rect: QRectF) -> None:
        """Set the scene rect and fit it into the viewport."""
        self._scene.setSceneRect(rect)
        if not rect.isNull():
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def _set_scene_rect_preserve_view(self, rect: QRectF) -> None:
        """Set the scene rect without disturbing the current viewport state."""
        state = self._capture_view_state()
        self._scene.setSceneRect(rect)
        self._restore_view_state(state)

    def _arrange_slides(self, *, preserve_view: bool = False):
        """Arrange slides and update the scene rect."""
        if not self._slides:
            self._scene.setSceneRect(QRectF())
            return

        total_rect = QRectF()
        for slide_item in self._slides.values():
            item_rect = slide_item.mapToScene(slide_item.boundingRect()).boundingRect()
            total_rect = total_rect.united(item_rect)

        if preserve_view:
            self._set_scene_rect_preserve_view(total_rect)
        else:
            self._set_scene_rect_fit_view(total_rect)

    def _dispose_overlay_item(self) -> None:
        self._restore_vqa_feature_groups_to_tiles()
        overlay = self._live_overlay()
        if overlay is None:
            self._overlay_item = None
            return
        try:
            overlay.shutdown()
        except Exception:
            pass
        try:
            self._scene.removeItem(overlay)
        except RuntimeError:
            pass
        self._overlay_item = None

    def clear_slides(self) -> None:
        """Remove all slides from the viewer."""
        self._clear_feature_selection()
        self._dispose_overlay_item()
        self._clear_pending_class_batches()
        self._scene.clear()
        self._slides.clear()
        self._slide_order.clear()
        self._slide_locks.clear()
        self._gamma.clear()
        self._pending_annotations.clear()
        self._pending_detections.clear()
        self._pending_features.clear()
        self._loading_paths.clear()  # Also clear any loading paths
        self._metadata_storage.clear()
        # Clear class feature groups to avoid dangling references
        if hasattr(self, '_class_feature_groups'):
            self._class_feature_groups.clear()
        self._feature_group_owners.clear()
        self._vqa_feature_wsi_id = None
        self._vqa_feature_state_key = None
        self._update_metadata_tooltip()
        log.info("All slides cleared from viewer")

    def get_slide_metadata(self, wsi_id: int):
        """Return cached metadata for a loaded slide, if available."""
        return self._metadata_storage.get(wsi_id)

    def wheelEvent(self, event):
        """Zoom in/out on mouse wheel."""
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        """Handle mouse press events for panning or starting item drag."""
        if event.button() == Qt.MouseButton.LeftButton:
            feature_hit = self._hit_test_feature_at_view_pos(event.pos())
            if feature_hit is not None:
                self._select_feature(*feature_hit)
                return

            self._clear_feature_selection()
            self._drag_start_pos = event.pos()

            # Overlay/Checkerboard mode: drag moves mov slide relative to ref
            if (
                self._view_mode in (ViewMode.OVERLAY, ViewMode.CHECKERBOARD)
                and self._overlay_item is not None
            ):
                slide_ids = self._loaded_slide_ids_in_display_order()
                id_mov = slide_ids[1] if len(slide_ids) >= 2 else None
                if id_mov is not None and self._slide_locks.get(id_mov, False):
                    # mov is locked — fall through to panning
                    pass
                else:
                    self._is_dragging_overlay = True
                    self._overlay_drag_scene_start = self.mapToScene(event.pos())
                    self.setDragMode(QGraphicsView.DragMode.NoDrag)
                    self.setCursor(Qt.CursorShape.SizeAllCursor)
                    return

            # Check if the press is on a selected item to start a drag
            items_under_cursor = self.items(event.pos())
            selected_items = self.scene().selectedItems()

            clicked_on_selected = any(item in selected_items for item in items_under_cursor if isinstance(item, TileItem))

            if clicked_on_selected:
                self._is_dragging_items = True
                self.setDragMode(QGraphicsView.DragMode.NoDrag)
                self._dragged_items_start_pos.clear()
                for item in selected_items:
                    if isinstance(item, TileItem):
                        self._dragged_items_start_pos[item] = item.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                # Do not call super() to prevent default drag mode from interfering
                return

        # Fallback to default behavior (panning)
        self._is_dragging_items = False
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        feature_hit = self._hit_test_feature_at_view_pos(event.pos())
        if feature_hit is None:
            super().contextMenuEvent(event)
            return

        self._select_feature(*feature_hit)
        _wsi_id, _class_name, feature_id, _group = feature_hit

        menu = QMenu(self)
        show_info_action = menu.addAction("Show info")
        chosen = menu.exec(event.globalPos())
        if chosen == show_info_action:
            self._show_feature_info_dialog(feature_id)
        event.accept()

    def mouseMoveEvent(self, event):
        """Handle mouse move for dragging items or panning the view."""
        if event.buttons() == Qt.MouseButton.LeftButton:
            if self._is_dragging_overlay and self._overlay_item is not None:
                scene_pos = self.mapToScene(event.pos())
                delta = scene_pos - self._overlay_drag_scene_start
                self._overlay_drag_scene_start = scene_pos
                ov = self._live_overlay()
                if ov is not None:
                    ov.set_mov_translate(delta.x(), delta.y())
                    self._update_vqa_feature_transform_from_overlay(ov)
                return

            if self._is_dragging_items:
                delta = self.mapToScene(event.pos()) - self.mapToScene(self._drag_start_pos)
                for item, start_pos in self._dragged_items_start_pos.items():
                    wsi_id = next((id_ for id_, tile in self._slides.items() if tile is item), None)
                    if wsi_id and not self._slide_locks.get(wsi_id, False):
                        item.setPos(start_pos + delta)
                return

        super().mouseMoveEvent(event)

        # Flashlight cursor tracking
        ov = self._live_overlay()
        if (ov is not None
                and hasattr(ov, "set_cursor_pos")
                and self._view_mode.value == "flashlight"):
            scene_pos = self.mapToScene(event.pos())
            ov.set_cursor_pos(scene_pos)

    def mouseReleaseEvent(self, event):
        """Handle mouse release events for panning or finishing a drag."""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._is_dragging_overlay:
                self._is_dragging_overlay = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                # Persist the new mov position: apply accumulated translation
                # back to the mov TileItem so normal mode and DB stay in sync
                self._sync_overlay_mov_to_tile()
                return

            if self._is_dragging_items:
                for item in self._dragged_items_start_pos.keys():
                    wsi_id = next((id_ for id_, tile in self._slides.items() if tile is item), None)
                    if wsi_id and not self._slide_locks.get(wsi_id, False):
                        self.report_wsi_position(wsi_id)

                self._is_dragging_items = False
                self._dragged_items_start_pos.clear()
                self.setCursor(Qt.CursorShape.ArrowCursor)
                # Do not call super() to prevent it from trying to finalize a drag
                return

        super().mouseReleaseEvent(event)
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def keyPressEvent(self, event):
        """Handle + / - keys to zoom in and out."""
        zoom_in_factor = 1.25
        zoom_out_factor = 1 / zoom_in_factor

        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):  # '+' or '=' on most layouts
            self.scale(zoom_in_factor, zoom_in_factor)
            return
        if key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.scale(zoom_out_factor, zoom_out_factor)
            return

        # Default handling for other keys
        super().keyPressEvent(event)

    def set_slide_opacity(self, wsi_id: int, opacity: float):
        """Set the opacity of a specific slide by its ID."""
        item = self._slides.get(wsi_id)
        if item:
            item.setOpacity(opacity)

    def set_slide_gamma(self, wsi_id: int, gamma: float):
        """Update gamma for given slide and trigger redraw."""
        gamma_q = self._quantize_gamma(gamma)
        if abs(self._gamma.get(wsi_id, 1.0) - gamma_q) < 1e-6:
            return

        self._gamma[wsi_id] = gamma_q
        item = self._slides.get(wsi_id)
        if item and hasattr(item, "set_gamma"):
            item.set_gamma(gamma_q)
        self._sync_flashlight_overlay_gammas()

    def _sync_flashlight_overlay_gammas(self) -> None:
        """Keep flashlight raw-tile gamma in sync with per-slide gamma."""
        if self._view_mode != ViewMode.FLASHLIGHT:
            return
        ov = self._live_overlay()
        if ov is None or not hasattr(ov, "set_flashlight_slide_gamma"):
            return
        pair = self.get_visible_vqa_pair()
        if pair is None:
            return
        id_ref, id_mov = pair
        ref_gamma = self._quantize_gamma(self._gamma.get(id_ref, 1.0))
        mov_gamma = self._quantize_gamma(self._gamma.get(id_mov, 1.0))
        ov.set_flashlight_slide_gamma(ref_gamma=ref_gamma, mov_gamma=mov_gamma)
        self._refresh_vqa_feature_overlay(force=True)

    @classmethod
    def _quantize_gamma(cls, gamma: float) -> float:
        snapped = round(round(gamma / cls._GAMMA_STEP) * cls._GAMMA_STEP, 2)
        return max(0.1, min(3.0, snapped))

    @classmethod
    def _normalize_gamma(cls, gamma: object) -> float:
        try:
            gamma_val = float(gamma)
        except (TypeError, ValueError):
            gamma_val = 1.0
        return cls._quantize_gamma(gamma_val)

    @staticmethod
    def _normalize_transfer_source_wsi_ids(raw_ids: object) -> Set[int]:
        if raw_ids is None:
            return set()

        if isinstance(raw_ids, (list, tuple, set)):
            values = raw_ids
        else:
            values = [raw_ids]

        out: Set[int] = set()
        for value in values:
            if isinstance(value, bool):
                continue
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                out.add(parsed)
        return out

    @staticmethod
    def _normalize_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return False

    def _clear_pending_class_batches(self, wsi_id: Optional[int] = None) -> None:
        """Drop pending class-group build jobs.

        Feature loading can finish concurrently for multiple WSIs. We therefore
        track batched build state per WSI and clear it explicitly when slides are
        removed/reloaded.
        """
        if not hasattr(self, "_pending_class_groups_v2"):
            self._pending_class_groups_v2 = {}
        if not hasattr(self, "_pending_class_groups_v3"):
            self._pending_class_groups_v3 = {}
        if not hasattr(self, "_pending_class_parent_tiles"):
            self._pending_class_parent_tiles = {}
        if not hasattr(self, "_pending_class_start_times"):
            self._pending_class_start_times = {}

        if wsi_id is None:
            self._pending_class_groups_v2.clear()
            self._pending_class_groups_v3.clear()
            self._pending_class_parent_tiles.clear()
            self._pending_class_start_times.clear()
            return

        sid = int(wsi_id)
        self._pending_class_groups_v2.pop(sid, None)
        self._pending_class_groups_v3.pop(sid, None)
        self._pending_class_parent_tiles.pop(sid, None)
        self._pending_class_start_times.pop(sid, None)

    def set_slide_visibility(self, path: str, visible: bool) -> None:
        """Set the visibility of a specific slide layer."""
        wsi_id = next((id_ for id_, slide in self._slides.items() if slide.importer.path == path), None)
        if wsi_id and wsi_id in self._slides:
            self._slides[wsi_id].setVisible(visible)

    def set_slide_position(self, wsi_id: int, pos_x: float, pos_y: float):
        """Set the position of a specific slide."""

        if wsi_id in self._slides:
            self._slides[wsi_id].setPos(pos_x, pos_y)
            # Expand scene rect if needed to ensure slide remains visible
            slide_rect = self._slides[wsi_id].mapToScene(self._slides[wsi_id].boundingRect()).boundingRect()
            self._set_scene_rect_preserve_view(self._scene.sceneRect().united(slide_rect))
            self._sync_active_overlay_geometry_from_slides()

    def set_slide_lock_status(self, wsi_id: int, is_locked: bool):
        """Set the lock status of a specific slide."""
        self._slide_locks[wsi_id] = is_locked
        if wsi_id in self._slides:
            # Movable items can be dragged by the user
            self._slides[wsi_id].setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, not is_locked)

    def report_wsi_position(self, wsi_id: int):
        """Emit the current position of a specific WSI."""
        if wsi_id in self._slides:
            pos = self._slides[wsi_id].pos()
            self.wsi_position_reported.emit(wsi_id, pos.x(), pos.y())

    # ------------------------------------------------------------------
    # Affine transform handling
    # ------------------------------------------------------------------

    def set_slide_transform(
        self,
        wsi_id: int,
        m00: float,
        m01: float,
        m02: float,
        m10: float,
        m11: float,
        m12: float,
    ) -> None:
        """Apply an affine transform to a slide."""
        if wsi_id in self._slides:
            transform = QTransform(m00, m10, m01, m11, m02, m12)
            self._slides[wsi_id].setTransform(transform)
            self._sync_active_overlay_geometry_from_slides()

    def get_slide_transform(
        self, wsi_id: int
    ) -> tuple[float, float, float, float, float, float] | None:
        """Return current affine transform elements for the slide."""
        if wsi_id in self._slides:
            t: QTransform = self._slides[wsi_id].transform()
            # Map to six-tuple matching DB order (m00, m01, m02, m10, m11, m12)
            # QTransform was created as: QTransform(m00, m10, m01, m11, m02, m12)
            # So we need to extract: m11()=m00, m21()=m01, dx()=m02, m12()=m10, m22()=m11, dy()=m12
            return (
                t.m11(),  # m00
                t.m21(),  # m01
                t.dx(),   # m02 (translation x)
                t.m12(),  # m10
                t.m22(),  # m11
                t.dy(),   # m12 (translation y)
            )
        return None

    # ------------------------------------------------------------------
    # Layer visibility toggling
    # ------------------------------------------------------------------

    def toggle_layer(self, layer_name: str, visible: bool) -> None:
        """Toggle visibility of annotation or detection layers.

        layer_name values:
            "positive_cells" – DetectionItem
            "ann:<class>" – AnnotationItem by class name
        """
        for item in self._scene.items():
            if layer_name == "positive_cells" and isinstance(item, DetectionItem):
                item.setVisible(visible)
            elif layer_name.startswith("ann:") and isinstance(item, AnnotationItem):
                cls = layer_name[4:]
                try:
                    if item.annotation.name == cls:
                        item.setVisible(visible)
                except AttributeError:
                    pass

    # ------------------------------------------------------------------
    # Batched feature creation
    # ------------------------------------------------------------------

    # TODO: REMOVE - Legacy V2 format handler. V3 format uses _create_class_groups_from_v3 instead.
    def _start_feature_batch_loading(self, wsi_id: int, parent_tile: TileItem):
        """Create ClassFeatureGroup items for all features grouped by class.
        
        OPTIMIZATION: Instead of creating 236k individual FeatureItem objects,
        we group all features by class and create one ClassFeatureGroup per class.
        This reduces scene items from ~236k to ~20 (one per class).
        
        Uses batched processing to keep UI responsive.
        
        DEPRECATED: This handles V2 (list) format. New code uses V3 (dict) format.
        """
        start_time = time.perf_counter()
        log.info(f"Starting grouped feature loading for WSI {wsi_id}")
        
        queue = self._feature_queues.get(wsi_id, [])
        if not queue:
            self._feature_queues.pop(wsi_id, None)
            return
        
        total_features = len(queue)
        
        # Group features by class (fast - ~100ms)
        t_group_start = time.perf_counter()
        class_groups: Dict[str, List[dict]] = {}
        for feat in queue:
            if not feat:
                continue
            class_name = feat.get("class_name") or "Unknown"
            if class_name not in class_groups:
                class_groups[class_name] = []
            class_groups[class_name].append(feat)
        
        t_group_end = time.perf_counter()
        log.info(f"[PROFILE] Grouped {total_features} features into {len(class_groups)} classes: {(t_group_end - t_group_start)*1000:.2f} ms")
        
        # Store class groups for this WSI for visibility toggling
        if not hasattr(self, '_class_feature_groups'):
            self._class_feature_groups: Dict[int, Dict[str, ClassFeatureGroup]] = {}
        self._class_feature_groups[wsi_id] = {}

        # Store data for batched processing (per WSI).
        self._clear_pending_class_batches(wsi_id)
        self._pending_class_groups_v2[wsi_id] = list(class_groups.items())
        self._pending_class_parent_tiles[wsi_id] = parent_tile
        self._pending_class_start_times[wsi_id] = start_time
        
        # Clear queue
        self._feature_queues.pop(wsi_id, None)
        
        # Start batched class group creation
        QTimer.singleShot(0, lambda sid=wsi_id: self._create_next_class_group(sid))
    
    # TODO: REMOVE - Legacy V2 format handler. V3 format uses _create_next_class_group_v3 instead.
    def _create_next_class_group(self, wsi_id: int):
        """Create next ClassFeatureGroup in batched manner to keep UI responsive."""
        pending = self._pending_class_groups_v2.get(wsi_id)
        if not pending:
            # All done (or WSI job was cancelled)
            start_time = self._pending_class_start_times.pop(wsi_id, None)
            self._pending_class_groups_v2.pop(wsi_id, None)
            self._pending_class_parent_tiles.pop(wsi_id, None)
            if start_time is not None:
                elapsed = time.perf_counter() - start_time
                log.info(f"⏱️  Feature grouped loading finished. Total time: {elapsed:.4f}s")
            return

        parent_tile = self._pending_class_parent_tiles.get(wsi_id)
        if parent_tile is None:
            self._clear_pending_class_batches(wsi_id)
            return
        
        # Process one class at a time
        class_name, features = pending.pop(0)
        
        t_start = time.perf_counter()
        
        # Get color from first feature
        color = features[0].get("color_rgb") if features else None
        
        # Create group
        group = ClassFeatureGroup(
            class_name=class_name,
            color=color,
            parent=parent_tile,
        )
        
        # Add all features to group
        for feat in features:
            coords = feat.get("coords", [])
            rings = feat.get("rings")
            if coords or rings:
                group.add_feature(coords, rings, feature_id=feat.get("feature_id"))
        
        # Finalize path
        group.finalize()
        
        # Check visibility
        is_visible = self._class_visibility_map.get(wsi_id, {}).get(class_name, False)
        group.setVisible(is_visible)
        
        # Store reference
        self._class_feature_groups[wsi_id][class_name] = group
        self._register_class_feature_group(wsi_id, class_name, group)
        self._refresh_vqa_feature_overlay()
        
        t_end = time.perf_counter()
        log.info(f"[PROFILE] Created ClassFeatureGroup '{class_name}' with {group.feature_count} features: {(t_end - t_start)*1000:.2f} ms")
        
        # Schedule next class group
        if pending:
            remaining = len(pending)
            log.debug(f"Remaining class groups to create: {remaining}")
            QTimer.singleShot(0, lambda sid=wsi_id: self._create_next_class_group(sid))
        else:
            # All done
            start_time = self._pending_class_start_times.pop(wsi_id, None)
            self._pending_class_groups_v2.pop(wsi_id, None)
            self._pending_class_parent_tiles.pop(wsi_id, None)
            if start_time is not None:
                elapsed = time.perf_counter() - start_time
                log.info(f"⏱️  Feature grouped loading finished. Total time: {elapsed:.4f}s")

    # ------------------------------------------------------------------
    # Feature decoding helpers
    # ------------------------------------------------------------------

    def _decode_feature_blob(self, blob):  # type: ignore[override]
        """Return standard feature dict from a packed MessagePack blob or already-decoded dict."""

        if isinstance(blob, dict):  # legacy/unpacked path
            return blob

        try:
            item = msgpack.unpackb(blob, raw=False)

            # New format from Feature.to_msgpack already contains desired keys
            if "coords" in item:
                return item  # Directly usable

            # Legacy fallback (older packed schema)
            coords_raw = json.loads(item.get("coords_json", "[]"))
            coords = [(pt["x"], pt["y"]) for pt in coords_raw]

            return {
                "coords": coords,
                "class_name": item.get("class_name"),
                "color_rgb": item.get("classification_color"),
            }
        except Exception as exc:  # pragma: no cover – defensive
            log.error("Failed to decode feature blob: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # Manual alignment helpers
    # ------------------------------------------------------------------

    def rotate_slide(self, wsi_id: int, delta_deg: float):
        """Rotate the slide with *wsi_id* by *delta_deg* degrees clockwise.*"""
        item = self._slides.get(wsi_id)
        if not item:
            return
        # Qt positive angle = CCW; clockwise -> negative
        rot = QTransform().rotate(-delta_deg)
        new_t = rot * item.transform()
        item.setTransform(new_t)

        # Update cumulative degree tracker
        self._turn_degrees[wsi_id] = self._turn_degrees.get(wsi_id, 0.0) + delta_deg
        self._sync_active_overlay_geometry_from_slides()

    def get_turn_degree(self, wsi_id: int) -> float | None:
        """Return current cumulative manual rotation angle for the slide."""
        return self._turn_degrees.get(wsi_id)

    def bring_slide_to_front(self, wsi_id: int, name: str) -> None:
        """Bring the specified slide to the front and update the overlay label."""
        # Only show label if the slide is actually loaded in the viewer
        if wsi_id not in self._slides:
            return
        self._active_slide_id = wsi_id
            
        # Update and show label
        self.active_slide_label.setText(name)
        self.active_slide_label.adjustSize()
        self._update_label_position()
        self.active_slide_label.show()
        
        # Reset Z-values: selected = 1.0, others = 0.0
        for wid, item in self._slides.items():
            if wid == wsi_id:
                item.setZValue(1.0)
            else:
                item.setZValue(0.0)
        if self._view_mode != ViewMode.NORMAL:
            self._rebuild_overlay_item()

    def hide_slide_label(self) -> None:
        """Hide the active slide label (e.g., when no slides are visible)."""
        self.active_slide_label.hide()
        self._active_slide_id: Optional[int] = None

    def resizeEvent(self, event):
        """Handle resize events to keep the label centered."""
        super().resizeEvent(event)
        self._update_label_position()
        self._update_metadata_icon_position()
        if self.loading_overlay.isVisible():
            self.loading_overlay.resize(self.size())

    def _update_label_position(self):
        """Center the label at the top of the viewer."""
        if self.active_slide_label.isVisible():
            x = (self.width() - self.active_slide_label.width()) // 2
            y = 10  # 10px from top
            self.active_slide_label.move(x, y)

    #@profile_function
    def highlight_class(self, class_name: str | None) -> None:
        """Highlight all FeatureItems/ClassFeatureGroups matching *class_name*.
        
        If *class_name* is None, clear all highlights.
        """
        # OPTIMIZATION: Use ClassFeatureGroup if available
        if hasattr(self, '_class_feature_groups'):
            for wsi_id, groups in list(self._class_feature_groups.items()):
                for group_class_name, group in list(groups.items()):
                    try:
                        if class_name and group_class_name == class_name:
                            group.set_highlight(True)
                        else:
                            group.set_highlight(False)
                    except RuntimeError:
                        # Object was deleted, remove from dict
                        groups.pop(group_class_name, None)
            return
        
        # Fallback: scan all items (legacy path)
        for item in self._scene.items():
            if isinstance(item, FeatureItem):
                if class_name and item.class_name == class_name:
                    item.set_highlight(True)
                else:
                    item.set_highlight(False)

    def _register_class_feature_group(self, wsi_id: int, class_name: str, group: ClassFeatureGroup) -> None:
        self._feature_group_owners[group] = (int(wsi_id), class_name)

    def _forget_class_feature_group(self, group: ClassFeatureGroup) -> None:
        owner = self._feature_group_owners.pop(group, None)
        if owner is None:
            return
        selected = self._selected_feature_key
        if selected is not None and selected[0] == owner[0] and selected[1] == owner[1]:
            self._clear_feature_selection()

    def _forget_wsi_class_groups(self, wsi_id: int) -> None:
        stale_groups = [
            group
            for group, owner in self._feature_group_owners.items()
            if owner[0] == int(wsi_id)
        ]
        for group in stale_groups:
            self._feature_group_owners.pop(group, None)

        selected = self._selected_feature_key
        if selected is not None and selected[0] == int(wsi_id):
            self._clear_feature_selection()

    def _clear_feature_selection(self) -> None:
        outline = self._selected_feature_outline
        if outline is not None:
            try:
                if outline.scene() is not None:
                    self._scene.removeItem(outline)
            except RuntimeError:
                pass
        self._selected_feature_outline = None
        self._selected_feature_key = None

    def _hit_test_feature_at_view_pos(
        self,
        view_pos,
    ) -> Optional[Tuple[int, str, int, ClassFeatureGroup]]:
        scene_pos = self.mapToScene(view_pos)

        hit_radius_px = 6
        view_x = int(round(float(view_pos.x())))
        view_y = int(round(float(view_pos.y())))
        scene_probe = self.mapToScene(QPoint(view_x + hit_radius_px, view_y))
        dx = float(scene_probe.x() - scene_pos.x())
        dy = float(scene_probe.y() - scene_pos.y())
        tolerance_scene = max(0.0, (dx * dx + dy * dy) ** 0.5)

        exact_groups: List[ClassFeatureGroup] = []
        seen_groups: Set[ClassFeatureGroup] = set()

        for item in self.items(view_pos):
            probe = item
            while probe is not None and not isinstance(probe, ClassFeatureGroup):
                probe = probe.parentItem()
            if not isinstance(probe, ClassFeatureGroup) or probe in seen_groups:
                continue
            seen_groups.add(probe)
            exact_groups.append(probe)

        for probe in exact_groups:
            feature_id = probe.find_feature_at_scene_pos(scene_pos)
            if feature_id is None:
                continue
            owner = self._feature_group_owners.get(probe)
            if owner is None:
                continue
            wsi_id, class_name = owner
            return (wsi_id, class_name, feature_id, probe)

        for probe in exact_groups:
            feature_id = probe.find_feature_at_scene_pos(scene_pos, tolerance=tolerance_scene)
            if feature_id is None:
                continue
            owner = self._feature_group_owners.get(probe)
            if owner is None:
                continue
            wsi_id, class_name = owner
            return (wsi_id, class_name, feature_id, probe)

        search_rect = QRect(
            view_x - hit_radius_px,
            view_y - hit_radius_px,
            hit_radius_px * 2 + 1,
            hit_radius_px * 2 + 1,
        )

        for item in self.items(search_rect):
            probe = item
            while probe is not None and not isinstance(probe, ClassFeatureGroup):
                probe = probe.parentItem()
            if not isinstance(probe, ClassFeatureGroup) or probe in seen_groups:
                continue
            seen_groups.add(probe)

            feature_id = probe.find_feature_at_scene_pos(scene_pos, tolerance=tolerance_scene)
            if feature_id is None:
                continue

            owner = self._feature_group_owners.get(probe)
            if owner is None:
                continue

            wsi_id, class_name = owner
            return (wsi_id, class_name, feature_id, probe)

        return None

    def _select_feature(
        self,
        wsi_id: int,
        class_name: str,
        feature_id: int,
        group: ClassFeatureGroup,
    ) -> None:
        if self._selected_feature_key == (wsi_id, class_name, feature_id):
            return

        self._clear_feature_selection()
        feature_path = group.get_feature_path(feature_id)
        if feature_path is None:
            return

        outline = QGraphicsPathItem(feature_path, group)
        pen = QPen(QColor(255, 255, 0), 3)
        pen.setCosmetic(True)
        outline.setPen(pen)
        outline.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        outline.setZValue(10_000.0)
        outline.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

        self._selected_feature_outline = outline
        self._selected_feature_key = (wsi_id, class_name, feature_id)

    def _show_feature_info_dialog(self, feature_id: int) -> None:
        if self.project_manager is None:
            QMessageBox.warning(self, "Show info", "Project manager is not available.")
            return

        info = self.project_manager.get_feature_info(feature_id)
        if not info:
            QMessageBox.information(self, "Show info", "Feature info is not available.")
            return

        from ..gui.dialogs.feature_info_dialog import FeatureInfoDialog

        dialog = FeatureInfoDialog(info, parent=self)
        dialog.exec()

    def _update_metadata_icon_position(self) -> None:
        """Position metadata icon in bottom-right corner."""
        if self.metadata_icon.isVisible():
            x = self.width() - self.metadata_icon.width() - 15
            y = self.height() - self.metadata_icon.height() - 15
            self.metadata_icon.move(x, y)

    def _update_metadata_tooltip(self) -> None:
        """Update metadata tooltip with information from all loaded slides."""
        if not self._metadata_storage:
            self.metadata_icon.hide()
            log.debug("No metadata available, hiding icon")
            return
        
        log.debug(f"Updating metadata tooltip for {len(self._metadata_storage)} slides")
        
        # Show metadata for all loaded slides
        tooltip_lines = []
        for wsi_id, metadata in self._metadata_storage.items():
            # Get slide name from slides dict
            slide_name = f"WSI {wsi_id}"
            if wsi_id in self._slides and hasattr(self._slides[wsi_id], 'importer'):
                import os
                slide_name = os.path.basename(self._slides[wsi_id].importer.path)
            
            tooltip_lines.append(f"{slide_name}")
            tooltip_lines.append(f"Dimensions: {metadata.width} × {metadata.height}")
            
            px, py = _resolve_pixel_size(metadata)
            if px is not None and py is not None:
                tooltip_lines.append(f"Pixel size: {px:.4f} × {py:.4f} µm")
            else:
                tooltip_lines.append("Pixel size: n/a")

            magnifications = getattr(metadata, "magnification_levels", None) or []
            if magnifications:
                tooltip_lines.append(
                    "Magnification: " + ", ".join(f"{int(m)}x" for m in magnifications)
                )
            else:
                tooltip_lines.append("Magnification: n/a")
            
            tooltip_lines.append(f"Levels: {len(metadata.level_downsamples)}")
            tooltip_lines.append(f"Format: {metadata.format_type}")
            
            add = _metadata_map(metadata)
            if "metadata_source" in add:
                tooltip_lines.append(f"Metadata source: {add['metadata_source']}")
            if "channels" in add:
                tooltip_lines.append(f"Channels: {_format_channel_list(add['channels'])}")
            if "z_slices" in add:
                tooltip_lines.append(f"Z-slices: {add['z_slices']}")
            
            tooltip_lines.append("")  # Empty line between slides
        
        # Use newline for plain text tooltip
        tooltip_text = "\n".join(tooltip_lines)
        log.debug(f"Setting tooltip text (length: {len(tooltip_text)})")
        
        self.metadata_icon.setToolTip(tooltip_text)
        self.metadata_icon.show()
        self._update_metadata_icon_position()
        log.debug(f"Metadata icon shown at position ({self.metadata_icon.x()}, {self.metadata_icon.y()})")

    #@profile_function
    def set_class_visibility(self, wsi_id: int, class_name: str, visible: bool) -> None:
        """Toggle visibility of all features of a specific class for a WSI."""
        # Check if we have items for this WSI
        if wsi_id not in self._slides:
            return
            
        # Update visibility map
        if wsi_id not in self._class_visibility_map:
            self._class_visibility_map[wsi_id] = {}
        self._class_visibility_map[wsi_id][class_name] = visible

        # OPTIMIZATION: Use ClassFeatureGroup if available (O(1) lookup)
        if hasattr(self, '_class_feature_groups') and wsi_id in self._class_feature_groups:
            group = self._class_feature_groups[wsi_id].get(class_name)
            if group:
                group.setVisible(visible)
                return
        
        # Fallback: scan children (legacy path for individual FeatureItems)
        tile = self._slides[wsi_id]
        for item in tile.childItems():
            if isinstance(item, FeatureItem) and item.class_name == class_name:
                item.setVisible(visible)

    #@profile_function
    def set_batch_class_visibility(self, wsi_id: int, class_names: List[str], visible: bool) -> None:
        """Set visibility for multiple classes at once."""
        if wsi_id not in self._slides:
            return

        # Update visibility map
        if wsi_id not in self._class_visibility_map:
            self._class_visibility_map[wsi_id] = {}
        
        target_classes = set(class_names)
        for name in target_classes:
            self._class_visibility_map[wsi_id][name] = visible

        # OPTIMIZATION: Use ClassFeatureGroup if available (O(n) where n = number of classes)
        if hasattr(self, '_class_feature_groups') and wsi_id in self._class_feature_groups:
            for class_name in target_classes:
                group = self._class_feature_groups[wsi_id].get(class_name)
                if group:
                    group.setVisible(visible)
            return

        # Fallback: scan children (legacy path)
        tile = self._slides[wsi_id]
        for item in tile.childItems():
            if isinstance(item, FeatureItem) and item.class_name in target_classes:
                item.setVisible(visible)

    # ------------------------------------------------------------------
    # Async Feature Loading
    # ------------------------------------------------------------------
    
    def reload_features(self, wsi_id: int, old_class_name: str = "", new_class_name: str = "") -> None:
        """Force reload features for a WSI (e.g., after class rename).
        
        Clears existing feature groups and reloads from cache/DB.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID
        old_class_name : str
            Old class name (for visibility map update)
        new_class_name : str
            New class name (for visibility map update)
        """
        log.info(f"Reloading features for WSI {wsi_id} (rename: '{old_class_name}' -> '{new_class_name}')")
        self._clear_pending_class_batches(wsi_id)
        
        # Update visibility map based on operation type
        if old_class_name and new_class_name and old_class_name != new_class_name:
            # Rename: transfer visibility from old to new
            if wsi_id not in self._class_visibility_map:
                self._class_visibility_map[wsi_id] = {}
            old_visibility = self._class_visibility_map[wsi_id].pop(old_class_name, False)
            self._class_visibility_map[wsi_id][new_class_name] = old_visibility
            log.debug(f"Updated visibility map: '{old_class_name}' -> '{new_class_name}' (visible={old_visibility})")
        elif old_class_name and not new_class_name:
            # Deletion: remove class from visibility map so it defaults to False on reload
            if wsi_id in self._class_visibility_map:
                self._class_visibility_map[wsi_id].pop(old_class_name, None)
                log.debug(f"Removed '{old_class_name}' from visibility map (deleted)")

            if self._remove_class_group_fast(wsi_id, old_class_name):
                log.info(
                    "Reloading features for WSI %s completed via fast delete path for class %r",
                    wsi_id,
                    old_class_name,
                )
                self.features_loading_finished.emit()
                if self._progress_widget:
                    QTimer.singleShot(250, self._progress_widget.reset)
                return
        
        # Clear existing class feature groups for this WSI
        if hasattr(self, '_class_feature_groups') and wsi_id in self._class_feature_groups:
            # Remove graphics items from scene
            for group in self._class_feature_groups[wsi_id].values():
                self._forget_class_feature_group(group)
                try:
                    self._scene.removeItem(group)
                except RuntimeError:
                    pass  # Already deleted
            del self._class_feature_groups[wsi_id]
        
        # Clear from loading set to allow reload
        self._feature_loading_wsis.discard(wsi_id)
        
        # Start async loading (will fetch fresh data since cache was invalidated)
        self._pending_feature_loads[wsi_id] = {}
        self._start_async_feature_loading(wsi_id)

    def _remove_class_group_fast(self, wsi_id: int, class_name: str) -> bool:
        """Remove a single class group from the scene without reloading all features."""
        if not hasattr(self, '_class_feature_groups'):
            return False

        groups = self._class_feature_groups.get(wsi_id)
        if not groups:
            return False

        group = groups.pop(class_name, None)
        if group is None:
            return False
        self._forget_class_feature_group(group)

        try:
            self._scene.removeItem(group)
        except RuntimeError:
            pass

        if not groups:
            del self._class_feature_groups[wsi_id]

        log.info(
            "Removed ClassFeatureGroup '%s' from viewer for WSI %s via fast path",
            class_name,
            wsi_id,
        )
        return True
    
    #@profile_function
    def _start_async_feature_loading(self, wsi_id: int) -> None:
        """Start background worker to load and pack features for WSI."""
        if not self.project_manager:
            log.warning(f"Cannot load features async for WSI {wsi_id}: project_manager not set")
            return
        
        if wsi_id in self._feature_loading_wsis:
            log.warning(f"Features already loading for WSI {wsi_id}")
            return
        
        # Get transform params
        transform_params = self._pending_feature_loads.pop(wsi_id, {})
        
        # Mark as loading
        self._feature_loading_wsis.add(wsi_id)
        
        # Notify UI that loading started
        self.features_loading_started.emit(wsi_id)
        
        # Create progress reporter for status bar
        if self._progress_widget:
            self._current_progress_reporter = ProgressReporter(text=f"Loading features for WSI {wsi_id}")
            self._progress_widget.attach(self._current_progress_reporter)
            self._current_progress_reporter.set_progress(0, f"Loading features for WSI {wsi_id}...")
        
        # Note: We don't show loading overlay for features to allow user to zoom/pan
        # Progress is shown in the status bar instead
        
        # Get project DB path from manager if available
        project_db_path = None
        if self.project_manager and hasattr(self.project_manager, 'db_path'):
            project_db_path = self.project_manager.db_path

        # Create and start worker
        worker = FeatureLoaderWorker(
            wsi_id, 
            self.project_manager, 
            self.feature_cache_manager,
            transform_params,
            project_db_path=project_db_path
        )
        worker.signals.features_ready.connect(self._on_features_loaded)
        worker.signals.error.connect(self._on_features_load_error)
        worker.signals.progress.connect(self._on_features_load_progress)
        
        self.thread_pool.start(worker)
        log.info(f"Started async feature loading worker for WSI {wsi_id}")
    
    #@profile_function
    def _on_features_loaded(self, wsi_id: int, features: list, transform_params: dict) -> None:
        """Handle features loaded in background thread (already unpacked)."""
        log.info(f"Features loaded for WSI {wsi_id}, count={len(features)}")
        
        # Remove from loading set
        self._feature_loading_wsis.discard(wsi_id)
        
        # Emit signal when all features have finished loading
        if not self._feature_loading_wsis:
            log.info("[PROFILE] Emitting features_loading_finished")
            self.features_loading_finished.emit()
            log.info("[PROFILE] features_loading_finished emitted")
        
        # Finish progress reporter
        if self._current_progress_reporter:
            self._current_progress_reporter.finish(f"Features loaded for WSI {wsi_id}")
            self._current_progress_reporter = None
        
        # Reset progress widget to idle after small delay
        if self._progress_widget:
            QTimer.singleShot(1500, self._progress_widget.reset)
        
        # Get the tile for this WSI
        tile = self._slides.get(wsi_id)
        if not tile:
            log.warning(f"WSI {wsi_id} no longer in viewer, discarding loaded features")
            return
        
        # Check if features is V3 format (dict grouped by class) or V2/V1 (list)
        log.debug(f"[DEBUG] features type: {type(features).__name__}, isinstance dict: {isinstance(features, dict)}")
        if isinstance(features, dict):
            # V3 format: already grouped by class
            # Format: {class_name: {color_rgb, features: [{r: rings}]}}
            total_features = sum(len(g["features"]) for g in features.values())
            log.info(f"Using V3 grouped format: {len(features)} classes, {total_features} features")
            self._v3_pending_wsi_id = wsi_id  # track for features_loading_finished
            self._create_class_groups_from_v3(wsi_id, tile, features)
        else:
            # V2/V1 format: list of feature dicts
            log.debug(f"[DEBUG] First item type: {type(features[0]).__name__ if features else 'empty'}")
            self._feature_queues[wsi_id] = features
            self._start_feature_batch_loading(wsi_id, tile)
            log.info(f"Queued {len(features)} features for display on WSI {wsi_id}")
    
    def _create_class_groups_from_v3(self, wsi_id: int, parent_tile: TileItem, class_groups: dict) -> None:
        """Create ClassFeatureGroups directly from V3 cache format.
        
        V3 format is already grouped by class, so we skip the grouping step.
        Format: {class_name: {color_rgb: tuple, features: [{r: rings}]}}
        """
        start_time = time.perf_counter()
        log.info(f"Creating ClassFeatureGroups from V3 cache for WSI {wsi_id}")
        
        # Store class groups for this WSI
        if not hasattr(self, '_class_feature_groups'):
            self._class_feature_groups: Dict[int, Dict[str, ClassFeatureGroup]] = {}
        self._forget_wsi_class_groups(wsi_id)
        self._class_feature_groups[wsi_id] = {}

        # Store data for batched processing (per WSI).
        self._clear_pending_class_batches(wsi_id)
        self._pending_class_groups_v3[wsi_id] = list(class_groups.items())
        self._pending_class_parent_tiles[wsi_id] = parent_tile
        self._pending_class_start_times[wsi_id] = start_time
        # Start batched class group creation
        QTimer.singleShot(0, lambda sid=wsi_id: self._create_next_class_group_v3(sid))
    
    def _create_next_class_group_v3(self, wsi_id: int):
        """Create next ClassFeatureGroup from V3 cache format.
        
        add_feature() is now O(1) (list append, no QPainterPath ops), so the
        entire class is processed in one tick.  QPainterPath is built lazily
        inside ClassFeatureGroup only when the class becomes visible.
        """
        pending = self._pending_class_groups_v3.get(wsi_id)
        if not pending:
            start_time = self._pending_class_start_times.pop(wsi_id, None)
            self._pending_class_groups_v3.pop(wsi_id, None)
            self._pending_class_parent_tiles.pop(wsi_id, None)
            if start_time is not None:
                elapsed = time.perf_counter() - start_time
                log.info(f"⏱️  Feature grouped loading (v3) finished. Total time: {elapsed:.4f}s")
            return

        parent_tile = self._pending_class_parent_tiles.get(wsi_id)
        if parent_tile is None:
            self._clear_pending_class_batches(wsi_id)
            return

        class_name, class_data = pending.pop(0)

        t_start = time.perf_counter()
        color = class_data.get("color_rgb")
        features = class_data.get("features", [])

        log.info("[PROFILE] [%s] constructing group...", class_name)
        group = ClassFeatureGroup(
            class_name=class_name,
            color=tuple(color) if color else None,
            parent=parent_tile,
        )
        log.info("[PROFILE] [%s] constructor done %.3fs", class_name, time.perf_counter() - t_start)

        # O(1) per feature — just appends rings to a list
        t2 = time.perf_counter()
        for feat in features:
            rings = feat.get("r", [])
            if rings:
                group.add_feature(rings[0] if rings else [], rings, feature_id=feat.get("id"))
        log.info("[PROFILE] [%s] add_feature loop done %.3fs", class_name, time.perf_counter() - t2)

        t3 = time.perf_counter()
        group.finalize()  # marks path_built=False, no QPainterPath built yet
        log.info("[PROFILE] [%s] finalize done %.3fs", class_name, time.perf_counter() - t3)

        vis_map = self._class_visibility_map.get(wsi_id, {})
        is_visible = vis_map.get(class_name, False)
        t4 = time.perf_counter()
        group.setVisible(is_visible)  # builds path only if is_visible=True
        log.info("[PROFILE] [%s] setVisible(%s) done %.3fs", class_name, is_visible, time.perf_counter() - t4)

        self._class_feature_groups[wsi_id][class_name] = group
        self._register_class_feature_group(wsi_id, class_name, group)
        self._refresh_vqa_feature_overlay()
        log.info(
            "[PROFILE] ClassFeatureGroup '%s': %d features, visible=%s, TOTAL %.3fs",
            class_name, group.feature_count, is_visible,
            time.perf_counter() - t_start,
        )

        # Yield to event loop between classes, or log completion
        if pending:
            QTimer.singleShot(0, lambda sid=wsi_id: self._create_next_class_group_v3(sid))
        else:
            start_time = self._pending_class_start_times.pop(wsi_id, None)
            self._pending_class_groups_v3.pop(wsi_id, None)
            self._pending_class_parent_tiles.pop(wsi_id, None)
            if start_time is not None:
                elapsed = time.perf_counter() - start_time
                log.info(f"⏱️  Feature grouped loading (v3) finished. Total time: {elapsed:.4f}s")

    def _on_features_load_progress(self, wsi_id: int, current: int, total: int) -> None:
        """Handle progress update from feature loading worker."""
        if self._current_progress_reporter:
            percentage = int((current / total) * 100) if total > 0 else 0
            self._current_progress_reporter.set_progress(
                percentage, 
                f"Loading features for WSI {wsi_id}: {current}/{total}"
            )
    
    def _on_features_load_error(self, wsi_id: int, error_msg: str) -> None:
        """Handle error during async feature loading."""
        log.error(f"Error loading features for WSI {wsi_id}: {error_msg}")
        self._feature_loading_wsis.discard(wsi_id)
        
        # Emit signal when all features have finished loading (even with errors)
        if not self._feature_loading_wsis:
            self.features_loading_finished.emit()

    # ------------------------------------------------------------------
    # Loading Overlay
    # ------------------------------------------------------------------
    def _show_loading_overlay(self):
        """Show the loading overlay covering the entire viewer."""
        self.loading_overlay.resize(self.size())
        self.loading_overlay.show()
        self.loading_overlay.raise_()
        self._loading_dots = 0
        self._update_loading_text()
        self._loading_timer.start(300)  # Update every 300ms

    def _hide_loading_overlay(self):
        """Hide the loading overlay."""
        self.loading_overlay.hide()
        self._loading_timer.stop()

    def _update_loading_text(self):
        """Animate the loading text."""
        self._loading_dots = (self._loading_dots + 1) % 4
        base_text = getattr(self, '_loading_base_text', 'Loading')
        self.loading_overlay.setText(f"{base_text}{'.' * self._loading_dots}")
    
    def _show_feature_loading_overlay(self, wsi_id: int):
        """Show loading overlay specifically for feature loading."""
        self._loading_base_text = f"Loading features for WSI {wsi_id}"
        self._show_loading_overlay()
    
    
    def _hide_feature_loading_overlay(self):
        """Hide feature loading overlay."""
        self._loading_base_text = 'Loading'
        self._hide_loading_overlay()

    # ------------------------------------------------------------------
    # Visual QA mode
    # ------------------------------------------------------------------

    def set_view_mode(self, mode: ViewMode) -> None:
        """Switch between Normal, RGB Overlay and Checkerboard rendering modes.

        In NORMAL mode all TileItems are shown as usual.
        In OVERLAY / CHECKERBOARD modes:
        - The first two loaded slides become Ref and Moving.
        - The individual TileItems are hidden.
        - A single OverlayTileItem replaces them in the scene.
        """
        if mode == self._view_mode:
            return

        old_mode = self._view_mode
        self._view_mode = mode

        if mode == ViewMode.NORMAL:
            # Remove overlay item, restore TileItems
            self._dispose_overlay_item()
            for tile in self._slides.values():
                tile.setVisible(True)
            self._arrange_slides(preserve_view=True)
            return

        # OVERLAY or CHECKERBOARD — need at least 2 slides
        slide_ids = self._loaded_slide_ids_in_display_order()
        if len(slide_ids) < 2:
            log.warning("Visual QA requires at least 2 loaded slides; staying in %s mode", old_mode)
            self._view_mode = old_mode
            return

        self._rebuild_overlay_item()

    def _rebuild_overlay_item(self) -> None:
        """(Re)create the OverlayTileItem from the first two loaded slides."""
        if self._view_mode == ViewMode.NORMAL:
            return

        pair = self._ordered_vqa_slide_ids()
        if pair is None:
            return

        id_ref, id_mov = pair
        tile_ref = self._slides[id_ref]
        tile_mov = self._slides[id_mov]

        importer_ref = tile_ref._importer
        importer_mov = tile_mov._importer

        # Use reference slide dimensions and current pyramid level
        w = tile_ref._slide_w
        h = tile_ref._slide_h
        init_level = getattr(tile_ref, "_level", 0)

        # Relative transform: mov in ref-item local pixel space
        # This is what OverlayTileItem needs to warp mov tiles into ref space
        t_ref = QTransform()  # identity — ref is the base coordinate system
        t_mov = self._relative_transform_ref_local_to_mov_local(tile_ref, tile_mov)
        active_tps = self.get_tps_warp_field(id_ref, id_mov)

        # Remove old overlay item if present
        self._dispose_overlay_item()

        # Hide individual TileItems
        for tile in self._slides.values():
            tile.setVisible(False)

        self._overlay_item = OverlayTileItem(
            importer_ref,
            importer_mov,
            slide_id_ref=id_ref,
            slide_id_mov=id_mov,
            raw_cache=self._raw_tile_cache,
            composite_cache=self._overlay_composite_cache,
            slide_dims=(w, h),
            mode=self._view_mode,
            level=init_level,
            opacity_ref=self._vqa_opacity_ref,
            opacity_mov=self._vqa_opacity_mov,
            cell_size=self._vqa_cell_size,
            deform_grid_spacing=self._vqa_deform_grid_spacing,
            grid_offset_x=self._vqa_grid_offset_x,
            grid_offset_y=self._vqa_grid_offset_y,
            flashlight_gamma_ref=self._gamma.get(id_ref, 1.0),
            flashlight_gamma_mov=self._gamma.get(id_mov, 1.0),
            transform_ref=t_ref,
            transform_mov=t_mov,
            tps_warp_field=active_tps,
        )
        # OverlayTileItem lives in scene coords starting at ref origin
        self._scene.addItem(self._overlay_item)
        self._overlay_item.setPos(tile_ref.pos())
        self._overlay_item.setTransform(tile_ref.transform())
        active_deform_warp = self.get_active_vqa_warp_field() if self._vqa_deform_grid_deformed else None
        if self._vqa_deform_grid_deformed and active_deform_warp is None:
            self._vqa_deform_grid_deformed = False
            self._vqa_deform_warp_field = None
        self._overlay_item.set_deform_grid_deformed(
            self._vqa_deform_grid_deformed,
            active_deform_warp,
        )

        total_rect = self._overlay_item.mapToScene(
            self._overlay_item.boundingRect()
        ).boundingRect()
        self._set_scene_rect_preserve_view(total_rect)

        # Pre-load tiles for the visible viewport so compositing starts
        # before the first paint() call (eliminates the initial gray flash).
        visible_scene = self.mapToScene(self.viewport().rect()).boundingRect()
        self._overlay_item.prefetch_visible(visible_scene)
        self._refresh_vqa_feature_overlay(force=True)

    @staticmethod
    def _scene_transform(tile) -> QTransform:
        """Return full scene transform for a TileItem: translate(pos) * item.transform()."""
        pos = tile.pos()
        t = QTransform.fromTranslate(pos.x(), pos.y()) * tile.transform()
        return t

    def _ordered_vqa_slide_ids(self) -> Optional[Tuple[int, int]]:
        """Return the current VQA role order as (reference, moving).

        The active/top slide from NORMAL becomes the moving slide in VQA, because
        it is the visually dominant/base image in flashlight and the slide being
        warped/compared in the other QA modes.
        """
        slide_ids = self._loaded_slide_ids_in_display_order()
        if len(slide_ids) < 2:
            return None

        current_active_id = getattr(self, '_active_slide_id', None)
        active_id = current_active_id if current_active_id in self._slides else None

        if active_id is None:
            return slide_ids[0], slide_ids[1]

        ref_id = next((sid for sid in slide_ids if sid != active_id), None)
        if ref_id is None:
            return None
        return ref_id, active_id

    def _loaded_slide_ids_in_display_order(self) -> List[int]:
        """Return loaded slide ids in the current requested display order."""
        slide_order = getattr(self, "_slide_order", [])
        ordered_loaded = [wsi_id for wsi_id in slide_order if wsi_id in self._slides]
        if len(ordered_loaded) == len(self._slides):
            return ordered_loaded

        for wsi_id in self._slides:
            if wsi_id not in ordered_loaded:
                ordered_loaded.append(wsi_id)
        return ordered_loaded

    @staticmethod
    def _relative_transform_ref_local_to_mov_local(tile_ref, tile_mov) -> QTransform:
        """Return the full ref-local -> mov-local transform from scene transforms."""
        t_ref_inv, ok = SlideViewer._scene_transform(tile_ref).inverted()
        if not ok:
            return QTransform()
        return t_ref_inv * SlideViewer._scene_transform(tile_mov)

    @staticmethod
    def _transform_signature(transform: QTransform) -> tuple[float, float, float, float, float, float]:
        return (
            transform.m11(),
            transform.m12(),
            transform.m21(),
            transform.m22(),
            transform.dx(),
            transform.dy(),
        )

    def _resolve_vqa_feature_wsi_id(self, pair: Tuple[int, int]) -> Optional[int]:
        active_id = getattr(self, "_active_slide_id", None)
        if active_id in pair:
            return active_id
        return pair[1]

    def _restore_vqa_feature_groups_to_tiles(self, wsi_id: Optional[int] = None) -> None:
        groups_by_wsi = getattr(self, "_class_feature_groups", None)
        if not groups_by_wsi:
            self._vqa_feature_wsi_id = None
            self._vqa_feature_state_key = None
            return

        target_ids = [wsi_id] if wsi_id is not None else list(groups_by_wsi.keys())
        for sid in target_ids:
            if sid is None:
                continue
            tile = self._slides.get(sid)
            if tile is None:
                continue
            for group in list(groups_by_wsi.get(sid, {}).values()):
                try:
                    if group.parentItem() is not tile:
                        group.setParentItem(tile)
                    if not group.transform().isIdentity():
                        group.setTransform(QTransform())
                except RuntimeError:
                    continue

        if wsi_id is None or wsi_id == self._vqa_feature_wsi_id:
            self._vqa_feature_wsi_id = None
        self._vqa_feature_state_key = None

    def _refresh_vqa_feature_overlay(self, *, force: bool = False) -> None:
        supports_feature_overlay = self._view_mode in (ViewMode.OVERLAY, ViewMode.FLASHLIGHT)
        if not supports_feature_overlay:
            self._restore_vqa_feature_groups_to_tiles()
            return

        overlay = self._live_overlay()
        if overlay is None:
            self._restore_vqa_feature_groups_to_tiles()
            return

        pair = self._ordered_vqa_slide_ids()
        if pair is None:
            self._restore_vqa_feature_groups_to_tiles()
            return

        feature_wsi_id = self._resolve_vqa_feature_wsi_id(pair)
        if feature_wsi_id is None:
            self._restore_vqa_feature_groups_to_tiles()
            return

        log.debug(
            "[VQA][features] mode=%s pair=%s active=%s feature_wsi_id=%s has_transferred=%s sources=%s",
            self._view_mode.value,
            pair,
            getattr(self, "_active_slide_id", None),
            feature_wsi_id,
            {sid: getattr(self, "_has_transferred_features", {}).get(sid, False) for sid in pair},
            {sid: sorted(getattr(self, "_transfer_source_wsi_ids", {}).get(sid, set())) for sid in pair},
        )

        prev_feature_wsi_id = getattr(self, "_vqa_feature_wsi_id", None)
        if prev_feature_wsi_id is not None and prev_feature_wsi_id != feature_wsi_id:
            self._restore_vqa_feature_groups_to_tiles(prev_feature_wsi_id)

        groups_by_wsi = getattr(self, "_class_feature_groups", None) or {}
        target_groups = groups_by_wsi.get(feature_wsi_id, {})
        if not target_groups:
            self._vqa_feature_wsi_id = feature_wsi_id
            self._vqa_feature_state_key = (
                self._view_mode.value,
                id(overlay),
                pair,
                feature_wsi_id,
                0,
                False,
                None,
            )
            return

        is_moving_feature_layer = feature_wsi_id == pair[1]
        target_transform = QTransform()
        transform_sig = None
        if is_moving_feature_layer:
            target_transform = overlay.get_mov_transform()
            transform_sig = self._transform_signature(target_transform)

        state_key = (
            self._view_mode.value,
            id(overlay),
            pair,
            feature_wsi_id,
            len(target_groups),
            is_moving_feature_layer,
            transform_sig,
        )
        if not force and state_key == self._vqa_feature_state_key:
            return

        for group in list(target_groups.values()):
            try:
                if group.parentItem() is not overlay:
                    group.setParentItem(overlay)
                if is_moving_feature_layer:
                    group.setTransform(target_transform)
                elif not group.transform().isIdentity():
                    group.setTransform(QTransform())
            except RuntimeError:
                continue

        self._vqa_feature_wsi_id = feature_wsi_id
        self._vqa_feature_state_key = state_key

    def _update_vqa_feature_transform_from_overlay(self, overlay) -> None:
        if overlay is None:
            return
        if self._view_mode not in (ViewMode.OVERLAY, ViewMode.FLASHLIGHT):
            return
        self._refresh_vqa_feature_overlay()

    def _sync_active_overlay_geometry_from_slides(self) -> None:
        """Keep the active VQA overlay item aligned with the current slide geometry."""
        if self._view_mode == ViewMode.NORMAL:
            return
        overlay = self._live_overlay()
        if overlay is None:
            return
        pair = self._ordered_vqa_slide_ids()
        if pair is None:
            return
        id_ref, id_mov = pair
        tile_ref = self._slides.get(id_ref)
        tile_mov = self._slides.get(id_mov)
        if tile_ref is None or tile_mov is None:
            return

        overlay.setPos(tile_ref.pos())
        overlay.setTransform(tile_ref.transform())
        overlay.update_transforms(
            QTransform(),
            self._relative_transform_ref_local_to_mov_local(tile_ref, tile_mov),
        )
        overlay.set_tps_warp_field(self.get_tps_warp_field(id_ref, id_mov))

        active_deform_warp = self.get_active_vqa_warp_field() if self._vqa_deform_grid_deformed else None
        if self._vqa_deform_grid_deformed and active_deform_warp is None:
            self._vqa_deform_grid_deformed = False
            self._vqa_deform_warp_field = None
        overlay.set_deform_grid_deformed(
            self._vqa_deform_grid_deformed,
            active_deform_warp,
        )

        total_rect = overlay.mapToScene(overlay.boundingRect()).boundingRect()
        self._set_scene_rect_preserve_view(total_rect)
        viewport = self.viewport()
        if viewport is not None:
            overlay.prefetch_visible(self.mapToScene(viewport.rect()).boundingRect())
        self._refresh_vqa_feature_overlay()

    def _sync_overlay_mov_to_tile(self) -> None:
        """After overlay drag, apply the accumulated mov translation to tile_mov.pos()
        and persist to DB via report_wsi_position.

        _overlay_item._transform_mov encodes T_rel = T_ref_inv * T_mov_full.
        New T_mov_full = T_ref * T_rel_new.
        From that we extract the new pos for tile_mov.
        """
        if self._overlay_item is None:
            return
        pair = self._ordered_vqa_slide_ids()
        if pair is None:
            return
        id_ref, id_mov = pair
        tile_ref = self._slides.get(id_ref)
        tile_mov = self._slides.get(id_mov)
        if tile_ref is None or tile_mov is None:
            return

        # Reconstruct full mov transform from new T_rel stored in overlay item
        t_rel_new = self._overlay_item.get_mov_transform()
        ref_pos = tile_ref.pos()
        t_ref = QTransform.fromTranslate(ref_pos.x(), ref_pos.y()) * tile_ref.transform()
        t_mov_new = t_ref * t_rel_new

        # Apply 2x2 part back to tile_mov.transform(), translation to setPos
        tile_mov.setTransform(QTransform(
            t_mov_new.m11(), t_mov_new.m12(),
            t_mov_new.m21(), t_mov_new.m22(),
            0.0, 0.0,
        ))
        tile_mov.setPos(t_mov_new.dx(), t_mov_new.dy())

        # Persist position
        self.report_wsi_position(id_mov)

    def _live_overlay(self):
        """Return _overlay_item if its C++ object is still alive, else None."""
        if self._overlay_item is None:
            return None
        try:
            # Any trivial attribute access raises RuntimeError if C++ is deleted
            _ = self._overlay_item.isVisible()
            return self._overlay_item
        except RuntimeError:
            self._overlay_item = None
            return None

    def register_tps_warp_field(
        self,
        ref_wsi_id: int,
        moving_wsi_id: int,
        warp_field: TPSWarpField,
    ) -> None:
        self._tps_warp_fields[(ref_wsi_id, moving_wsi_id)] = warp_field
        is_visible_pair = self.get_visible_vqa_pair() == (ref_wsi_id, moving_wsi_id)
        ov = self._live_overlay()
        if ov is not None and is_visible_pair:
            ov.set_tps_warp_field(warp_field)
        if self._vqa_deform_grid_deformed and is_visible_pair:
            self.set_vqa_deform_grid_deformed(True, warp_field)

    def remove_tps_warp_field(self, ref_wsi_id: int, moving_wsi_id: int) -> None:
        self._tps_warp_fields.pop((ref_wsi_id, moving_wsi_id), None)
        is_visible_pair = self.get_visible_vqa_pair() == (ref_wsi_id, moving_wsi_id)
        ov = self._live_overlay()
        if ov is not None and is_visible_pair:
            ov.set_tps_warp_field(None)
        if self._vqa_deform_grid_deformed and is_visible_pair:
            self.set_vqa_deform_grid_deformed(False, None)

    def clear_tps_warp_fields(self) -> None:
        """Drop all registered pairwise TPS warp fields."""
        self._tps_warp_fields.clear()
        self._vqa_deform_grid_deformed = False
        self._vqa_deform_warp_field = None
        ov = self._live_overlay()
        if ov is not None:
            ov.set_tps_warp_field(None)
            if hasattr(ov, "set_deform_grid_deformed"):
                ov.set_deform_grid_deformed(False, None)

    def get_tps_warp_field(self, ref_wsi_id: int, moving_wsi_id: int) -> Optional[TPSWarpField]:
        return self._tps_warp_fields.get((ref_wsi_id, moving_wsi_id))

    def get_visible_vqa_pair(self) -> Optional[Tuple[int, int]]:
        return self._ordered_vqa_slide_ids()

    def get_active_vqa_warp_pair(self) -> Optional[Tuple[int, int]]:
        pair = self.get_visible_vqa_pair()
        if pair is None:
            return None
        active_pair = pair if pair in self._tps_warp_fields else None
        return active_pair

    def get_active_vqa_warp_field(self) -> Optional[TPSWarpField]:
        pair = self.get_active_vqa_warp_pair()
        if pair is None:
            return None
        warp_field = self._tps_warp_fields.get(pair)
        return warp_field

    def set_vqa_opacity_ref(self, opacity: float) -> None:
        """Update reference opacity for RGB overlay."""
        self._vqa_opacity_ref = max(0.0, min(1.0, opacity))
        ov = self._live_overlay()
        if ov is not None:
            ov.set_opacity_ref(self._vqa_opacity_ref)

    def set_vqa_opacity_mov(self, opacity: float) -> None:
        """Update moving opacity for RGB overlay."""
        self._vqa_opacity_mov = max(0.0, min(1.0, opacity))
        ov = self._live_overlay()
        if ov is not None:
            ov.set_opacity_mov(self._vqa_opacity_mov)

    def set_vqa_cell_size(self, cell_size: int) -> None:
        """Update checkerboard cell size."""
        self._vqa_cell_size = max(1, cell_size)
        ov = self._live_overlay()
        if ov is not None:
            ov.set_cell_size(self._vqa_cell_size)

    def set_vqa_grid_offset(self, offset_x: int, offset_y: int) -> None:
        """Shift the checkerboard grid."""
        self._vqa_grid_offset_x = offset_x
        self._vqa_grid_offset_y = offset_y
        ov = self._live_overlay()
        if ov is not None:
            ov.set_grid_offset(offset_x, offset_y)

    def set_vqa_flashlight_radius(self, radius: int) -> None:
        """Update flashlight spotlight radius (in screen pixels)."""
        self._vqa_flashlight_radius = radius
        ov = self._live_overlay()
        if ov is not None and hasattr(ov, "set_flashlight_radius"):
            ov.set_flashlight_radius(radius)

    def set_vqa_deform_grid_deformed(self, deformed: bool, warp_field=None) -> None:
        """Switch deformation grid between regular and TPS-warped mode."""
        active_warp = warp_field
        if deformed and active_warp is None:
            active_warp = self.get_active_vqa_warp_field()
        if active_warp is None:
            deformed = False
        self._vqa_deform_grid_deformed = deformed
        self._vqa_deform_warp_field = active_warp if deformed else None
        ov = self._live_overlay()
        if ov is not None and hasattr(ov, "set_deform_grid_deformed"):
            ov.set_deform_grid_deformed(
                self._vqa_deform_grid_deformed,
                self._vqa_deform_warp_field,
            )

    def set_vqa_deform_grid_spacing(self, spacing: int) -> None:
        """Update TPS deformation-grid spacing in pixels."""
        self._vqa_deform_grid_spacing = max(1, int(spacing))
        ov = self._live_overlay()
        if ov is not None and hasattr(ov, "set_deform_grid_spacing"):
            ov.set_deform_grid_spacing(self._vqa_deform_grid_spacing)

    # ------------------------------------------------------------------
    # Profiling Paint Event
    # ------------------------------------------------------------------
    #@profile_function
    def paintEvent(self, event):
        """Profile the full view repaint."""
        super().paintEvent(event)










