"""LandmarkDialog – manual landmark placement for TPS alignment.

Layout
------
  ┌──────────────────────────────────────────────────────┐
  │  [Ref label]          │  [Mov label]                 │
  │  SlidePickWidget      │  SlidePickWidget              │
  │  (click to add ref)   │  (click to add mov)           │
  ├───────────────────────┴──────────────────────────────┤
  │  Landmark table  (ref_x, ref_y, mov_x, mov_y, TRE)   │
  ├──────────────────────────────────────────────────────┤
  │  [Auto-Refine NCC]  [Fit TPS]  TRE: --  [Apply/Save] │
  └──────────────────────────────────────────────────────┘

Usage
-----
1. User clicks in the reference panel → adds a ref point.
2. User clicks in the moving panel → pairs with the pending ref point.
3. Repeat for N ≥ 3 pairs.
4. "Fit TPS" previews the warp; "Apply & Save" persists to DB.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QRectF
from PyQt6.QtGui import (
    QColor, QPen, QBrush, QPainter, QFont, QCursor, QPixmap, QImage, QPainterPath,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QGraphicsScene,
    QGraphicsView,
    QGraphicsEllipseItem,
    QGraphicsTextItem,
    QGraphicsPixmapItem,
    QGraphicsPathItem,
    QGraphicsItem,
)

log = logging.getLogger(__name__)

from ...logic.config_loader import get_config
from ..detail_panels.layer_controls_panel import LayerControlsPanel

# ---------------------------------------------------------------------------
# Tiny landmark-pick view
# ---------------------------------------------------------------------------

class _LandmarkView(QGraphicsView):
    """A minimal QGraphicsView that emits clicked scene coordinates."""

    point_picked = pyqtSignal(float, float)
    zoom_changed = pyqtSignal(float)  # emits zoom relative to fit-to-view

    def __init__(self, label: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontSavePainterState, True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QColor(40, 40, 40))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(300, 300)

        self._label = label
        self._picking = False
        self._markers: list = []
        self._pending_marker: list = []  # temporary marker before pair is complete
        self._feature_groups: dict[str, QGraphicsPixmapItem] = {}
        self._scale_x: float = 1.0
        self._scale_y: float = 1.0
        self._base_zoom: float = 1.0
        self._thumb_arr: Optional[np.ndarray] = None

        # Placeholder text
        self._placeholder = self._scene.addText(
            f"{label}\n\n(No image loaded)\nUse slide coordinates",
            QFont("Arial", 12),
        )
        self._placeholder.setDefaultTextColor(QColor(180, 180, 180))
        self._placeholder.setPos(-100, -30)

    def load_slide(self, path: str, thumb_size: int = 8192) -> None:
        """Load a thumbnail of the slide and display it in the scene.

        Uses the application's ThumbnailLoader (supports VSI via slideio,
        SVS/NDPI via openslide, etc.) rather than calling openslide directly.

        Parameters
        ----------
        path:
            Absolute path to the WSI file.
        thumb_size:
            Maximum thumbnail dimension in pixels. The dialog now passes this
            from merged runtime config; ``8192`` remains only a local fallback.
        """
        try:
            from ...logic.thumbnail_loader import ThumbnailLoader
            from ...wsi.importer import WSIImporter

            # Get full-res dimensions for scale factor calculation
            importer = WSIImporter(path)
            importer.open()
            full_w, full_h = importer.level_dimensions[0]

            # Load thumbnail as RGB numpy array (H, W, 3)
            arr = ThumbnailLoader.get(path, size=thumb_size)
            th, tw = arr.shape[:2]

            # Store scale factor: scene_px * _scale → full-res px
            self._scale_x = full_w / tw
            self._scale_y = full_h / th

            # Store array for NCC auto-refinement
            self._thumb_arr = arr[..., :3].copy()

            # numpy RGB → QImage → QPixmap
            arr_rgb = arr[..., :3]
            if not arr_rgb.flags["C_CONTIGUOUS"]:
                import numpy as np
                arr_rgb = np.ascontiguousarray(arr_rgb)
            bytes_per_line = arr_rgb.shape[1] * 3
            qimg = QImage(
                arr_rgb.tobytes(),
                arr_rgb.shape[1],
                arr_rgb.shape[0],
                bytes_per_line,
                QImage.Format.Format_RGB888,
            )
            pixmap = QPixmap.fromImage(qimg)

            # Remove placeholder, add pixmap
            if self._placeholder is not None:
                self._scene.removeItem(self._placeholder)
                self._placeholder = None

            pixmap_item = self._scene.addPixmap(pixmap)
            pixmap_item.setZValue(-1)
            self._scene.setSceneRect(pixmap_item.boundingRect())
            self.fitInView(pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
            self._base_zoom = self.current_zoom()

        except Exception as exc:
            log.warning("Could not load slide thumbnail for %s: %s", path, exc)

    def set_picking(self, enabled: bool) -> None:
        """Enable/disable landmark picking mode."""
        self._picking = enabled
        if enabled:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(QCursor(Qt.CursorShape.CrossCursor))
            self.setStyleSheet("QGraphicsView { border: 3px solid #f0a500; }")
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.viewport().unsetCursor()
            self.setStyleSheet("")

    def add_marker(
        self,
        x: float,
        y: float,
        index: int,
        color: QColor,
        *,
        label: str | None = None,
        pen_style: Qt.PenStyle = Qt.PenStyle.SolidLine,
        radius: float = 8.0,
        fill_alpha: int = 120,
        label_color: QColor | None = None,
        selected: bool = False,
        dimmed: bool = False,
    ) -> None:
        """Draw a landmark marker at scene position (x, y)."""
        r = radius + (2.0 if selected else 0.0)
        pen_width = 3 if selected else 2
        item_opacity = 0.35 if dimmed else 1.0
        ellipse = self._scene.addEllipse(
            x - r, y - r, r * 2, r * 2,
            QPen(color, pen_width, pen_style),
            QBrush(QColor(color.red(), color.green(), color.blue(), fill_alpha)),
        )
        ellipse.setZValue(4)
        ellipse.setOpacity(item_opacity)

        pin_head_radius = max(5.0, radius * 0.7)
        pin_stem_height = max(12.0, radius * 1.8)
        pin_path = QPainterPath(QPointF(0.0, 0.0))
        pin_path.lineTo(0.0, -pin_stem_height)
        pin_path.addEllipse(
            QRectF(
                -pin_head_radius,
                -pin_stem_height - pin_head_radius * 2.0,
                pin_head_radius * 2.0,
                pin_head_radius * 2.0,
            )
        )
        pin = QGraphicsPathItem(pin_path)
        pin.setPen(QPen(color, pen_width, pen_style))
        pin.setBrush(
            QBrush(QColor(color.red(), color.green(), color.blue(), min(255, fill_alpha + 80)))
        )
        pin.setPos(x, y)
        pin.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        pin.setZValue(8 if selected else 6)
        pin.setOpacity(item_opacity)
        self._scene.addItem(pin)

        text = None
        if label is not None:
            text = self._scene.addText(label, QFont("Arial", 8, QFont.Weight.Bold))
            text.setDefaultTextColor(label_color or QColor(220, 20, 60))
            text_rect = text.boundingRect()
            text.setPos(
                x - text_rect.width() * 0.5,
                y - pin_stem_height - pin_head_radius - text_rect.height() * 0.5,
            )
            text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            text.setZValue(9 if selected else 7)
            text.setOpacity(item_opacity)
        self._markers.append((ellipse, text, pin))

    def clear_pending_marker(self) -> None:
        """Remove the temporary pending marker."""
        for item in self._pending_marker:
            self._scene.removeItem(item)
        self._pending_marker.clear()

    def set_selected_marker(self, scene_x: float, scene_y: float) -> None:
        """Draw a bright highlight ring around the selected landmark."""
        self.clear_selected_marker()
        r = 18.0
        pen = QPen(QColor(255, 60, 60), 3)
        ring = self._scene.addEllipse(
            scene_x - r, scene_y - r, r * 2, r * 2,
            pen, QBrush(Qt.BrushStyle.NoBrush)
        )
        ring.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        ring.setZValue(10)

        center_dot = self._scene.addEllipse(
            scene_x - 4.0,
            scene_y - 4.0,
            8.0,
            8.0,
            QPen(QColor(255, 255, 255), 2),
            QBrush(QColor(255, 60, 60)),
        )
        center_dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        center_dot.setZValue(11)
        self._selected_marker = [ring, center_dot]

    def clear_selected_marker(self) -> None:
        for item in getattr(self, "_selected_marker", []):
            self._scene.removeItem(item)
        self._selected_marker = []

    def add_pending_marker(self, x: float, y: float) -> None:
        """Draw a temporary yellow dashed marker at scene position (x, y)."""
        self.clear_pending_marker()
        r = 10.0
        pen = QPen(QColor(255, 220, 0), 2, Qt.PenStyle.DashLine)
        ellipse = self._scene.addEllipse(x - r, y - r, r * 2, r * 2, pen, QBrush(QColor(255, 220, 0, 60)))
        text = self._scene.addText("?", QFont("Arial", 8, QFont.Weight.Bold))
        text.setDefaultTextColor(QColor(255, 220, 0))
        text.setPos(x - r * 0.3, y - r * 1.1)
        self._pending_marker.extend([ellipse, text])

    def clear_markers(self) -> None:
        for ellipse, text, pin in self._markers:
            self._scene.removeItem(ellipse)
            if text is not None:
                self._scene.removeItem(text)
            self._scene.removeItem(pin)
        self._markers.clear()
        self.clear_pending_marker()
        self.clear_selected_marker()

    def clear_feature_overlay(self) -> None:
        for group in self._feature_groups.values():
            try:
                if group.scene() is not None:
                    self._scene.removeItem(group)
            except RuntimeError:
                pass
        self._feature_groups.clear()

    def set_feature_overlay(
        self,
        classes: Sequence[dict[str, Any]],
        features_by_class: dict[str, list[dict[str, Any]]],
        visibility: dict[str, bool],
    ) -> None:
        self.clear_feature_overlay()
        for cls in classes:
            class_name = str(cls.get("name") or "Unknown")
            color = cls.get("color")
            pixmap = self._build_feature_class_pixmap(
                color=color,
                features=features_by_class.get(class_name, []),
            )
            if pixmap is None:
                continue
            item = self._scene.addPixmap(pixmap)
            item.setTransformationMode(Qt.TransformationMode.FastTransformation)
            item.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
            item.setZValue(2.0)
            item.setVisible(bool(visibility.get(class_name, False)))
            item.setOpacity(1.0)
            self._feature_groups[class_name] = item

    def set_feature_class_visibility(self, class_name: str, visible: bool) -> None:
        group = self._feature_groups.get(str(class_name))
        if group is not None:
            group.setVisible(bool(visible))

    def set_all_feature_classes_visibility(self, visible: bool) -> None:
        for group in self._feature_groups.values():
            group.setVisible(bool(visible))

    def highlight_feature_class(self, class_name: str | None) -> None:
        target = str(class_name) if class_name else None
        for group_name, group in self._feature_groups.items():
            if target is None:
                group.setOpacity(1.0)
            elif group_name == target:
                group.setOpacity(1.0)
            else:
                group.setOpacity(0.22)

    def _build_feature_class_pixmap(
        self,
        *,
        color: Any,
        features: Sequence[dict[str, Any]],
    ) -> QPixmap | None:
        scene_rect = self._scene.sceneRect()
        width = max(int(round(scene_rect.width())), 1)
        height = max(int(round(scene_rect.height())), 1)
        if width <= 0 or height <= 0:
            return None

        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        for feature in features:
            rings = self._scale_feature_rings(feature.get("rings") or [])
            coords = self._scale_feature_ring(feature.get("coords") or [])
            polygon_rings = rings or ([coords] if coords else [])
            self._append_rings_to_path(path, polygon_rings)

        if path.isEmpty():
            return None

        image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rgb = QColor(*color) if color else QColor(128, 128, 128)
        pen = QPen(rgb, 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(rgb.red(), rgb.green(), rgb.blue(), 40)))
        painter.drawPath(path)
        painter.end()
        return QPixmap.fromImage(image)

    @staticmethod
    def _append_rings_to_path(
        path: QPainterPath,
        rings: Sequence[Sequence[tuple[float, float]]],
    ) -> None:
        for ring_coords in rings:
            if not ring_coords:
                continue
            path.moveTo(QPointF(ring_coords[0][0], ring_coords[0][1]))
            for x, y in ring_coords[1:]:
                path.lineTo(QPointF(x, y))
            path.closeSubpath()

    def _scale_feature_rings(
        self,
        rings: Sequence[Sequence[tuple[float, float]]],
    ) -> list[list[tuple[float, float]]]:
        scaled: list[list[tuple[float, float]]] = []
        for ring in rings:
            ring_scaled = self._scale_feature_ring(ring)
            if ring_scaled:
                scaled.append(ring_scaled)
        return scaled

    def _scale_feature_ring(
        self,
        ring: Sequence[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        scaled: list[tuple[float, float]] = []
        sx = float(self._scale_x) if self._scale_x else 1.0
        sy = float(self._scale_y) if self._scale_y else 1.0
        for x, y in ring:
            try:
                scaled.append((float(x) / sx, float(y) / sy))
            except Exception:
                continue
        return scaled

    def mousePressEvent(self, event) -> None:
        if self._picking and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            # Emit full-resolution pixel coordinates
            self.point_picked.emit(
                scene_pos.x() * self._scale_x,
                scene_pos.y() * self._scale_y,
            )
            return
        super().mousePressEvent(event)

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)
        self.zoom_changed.emit(self.current_zoom_ratio())

    def current_zoom(self) -> float:
        """Return the current absolute scene-to-viewport scale."""
        return max(abs(self.transform().m11()), 1e-6)

    def current_zoom_ratio(self) -> float:
        """Return zoom relative to the fit-to-view baseline."""
        return max(self.current_zoom() / max(self._base_zoom, 1e-6), 1e-6)

    def sync_zoom(self, zoom_ratio: float) -> None:
        """Apply a relative zoom level without emitting zoom_changed."""
        center = self.mapToScene(self.viewport().rect().center())
        zoom_value = self._base_zoom * float(max(zoom_ratio, 1e-6))
        self.resetTransform()
        self.scale(zoom_value, zoom_value)
        self.centerOn(center)


class _SuggestSetPickerDialog(QDialog):
    """Pick one suggested landmark set from a scored list."""

    def __init__(self, suggested_sets: Sequence[Any], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._suggested_sets = list(suggested_sets)
        self.setWindowTitle("Select Suggested Point Set")
        self.setMinimumWidth(860)

        root = QVBoxLayout(self)
        info = QLabel(
            "Each row is a landmark set candidate. Lower TRE (LOO) is better. "
            "Select one set to load into Suggested rows."
        )
        info.setWordWrap(True)
        root.addWidget(info)

        self._table = QTableWidget(len(self._suggested_sets), 8)
        self._table.setHorizontalHeaderLabels(
            [
                "Set",
                "Points",
                "TRE (LOO)",
                "TRE p90",
                "Mean NCC",
                "Inliers",
                "Detector",
                "Thumb",
            ]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        for row, item in enumerate(self._suggested_sets):
            values = [
                str(getattr(item, "name", f"Set {row + 1}")),
                str(len(getattr(item, "suggestions", []))),
                self._format_metric(getattr(item, "tre_loo_mean", None), decimals=2),
                self._format_metric(getattr(item, "tre_loo_p90", None), decimals=2),
                self._format_metric(getattr(item, "mean_ncc", None), decimals=3),
                str(getattr(item, "ransac_inliers", 0)),
                str(getattr(item, "detector_name", "?")),
                str(getattr(item, "working_thumb_size", 0)),
            ]
            for col, text in enumerate(values):
                self._table.setItem(row, col, QTableWidgetItem(text))

        if self._suggested_sets:
            self._table.selectRow(0)
        root.addWidget(self._table)

        buttons = QDialogButtonBox()
        buttons.addButton("Use Selected Set", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    @staticmethod
    def _format_metric(value: float | None, *, decimals: int) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.{int(decimals)}f}"

    def selected_index(self) -> int | None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return None
        row = int(rows[0].row())
        if row < 0 or row >= len(self._suggested_sets):
            return None
        return row


# ---------------------------------------------------------------------------
# Main dialog
# ---------------------------------------------------------------------------

class LandmarkDialog(QDialog):
    """Dialog for placing and managing TPS landmark pairs.

    Signals
    -------
    tps_applied : int, int, object
        Emitted when the user clicks "Apply & Save".
        Carries (moving_wsi_id, ref_wsi_id, TPSWarpField).
    """

    tps_applied = pyqtSignal(int, int, object)

    def __init__(
        self,
        project_manager,
        moving_wsi_id: int,
        ref_wsi_id: int,
        ref_path: Optional[str] = None,
        mov_path: Optional[str] = None,
        initial_affine_fullres: np.ndarray | None = None,
        initial_moving_class_visibility: Optional[dict[str, bool]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.pm = project_manager
        self.moving_wsi_id = moving_wsi_id
        self.ref_wsi_id = ref_wsi_id

        self._ref_pts: List[Tuple[float, float]] = []
        self._mov_pts: List[Tuple[float, float]] = []
        self._pending_ref: Optional[Tuple[float, float]] = None
        self._last_tre: Optional[float] = None
        self._last_loo_dists: Optional[list] = None  # per-point LOO distances
        self._last_jacobian_stats: Optional[dict] = None
        self._last_fit_signature: Optional[tuple] = None
        self._last_fold_warning_signature: Optional[tuple] = None
        self._has_saved_alignment: bool = False

        cfg = get_config()
        self._dialog_thumb_size = int(cfg.landmarks.dialog.thumb_size)
        self._suggest_ncc_min_score = float(cfg.landmarks.suggest_points.ncc_min_score)
        self._initial_affine_fullres = (
            np.asarray(initial_affine_fullres, dtype=np.float64)
            if initial_affine_fullres is not None
            else None
        )
        self._suggested_pairs = []
        self._suggested_sets = []
        self._selected_set_metrics: dict[str, Any] | None = None
        self._selected_set_signature: tuple[tuple[float, float, float, float], ...] | None = None
        self._moving_feature_classes: list[dict[str, Any]] = []
        self._moving_features_by_class: dict[str, list[dict[str, Any]]] = {}
        self._moving_class_visibility: dict[str, bool] = dict(initial_moving_class_visibility or {})

        self._ref_path = ref_path
        self._mov_path = mov_path

        # Read mpp (µm/px) from reference slide for physical TRE display
        self._ref_mpp: Optional[float] = None
        self._ref_mpp_y: Optional[float] = None
        self._ref_objective_label: Optional[str] = None
        self._ref_metadata_source: str = "unknown"
        self._ref_slide_width: Optional[int] = None
        self._ref_slide_height: Optional[int] = None
        if ref_path:
            try:
                from ...logic.wsi_metadata import resolve_slide_metadata

                meta, meta_source = resolve_slide_metadata(
                    session=self.pm.db,
                    wsi_id=self.ref_wsi_id,
                    wsi_path=ref_path,
                )
                width = int(getattr(meta, "width", 0))
                height = int(getattr(meta, "height", 0))
                self._ref_slide_width = width or None
                self._ref_slide_height = height or None
                self._ref_metadata_source = str(meta_source or "unknown")
                mpp_x = getattr(meta, "pixel_size_x", 0.0)
                mpp_y = getattr(meta, "pixel_size_y", 0.0)
                if mpp_x and mpp_x > 0:
                    self._ref_mpp = float(mpp_x)
                if mpp_y and mpp_y > 0:
                    self._ref_mpp_y = float(mpp_y)
                magnification_levels = list(getattr(meta, "magnification_levels", []) or [])
                if magnification_levels:
                    self._ref_objective_label = f"{int(round(float(magnification_levels[0])))}x"
            except Exception:
                pass

        self.setWindowTitle("Smart Landmark Alignment (TPS)")
        self.setMinimumSize(900, 620)
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMaximizeButtonHint
        )
        self._build_ui()
        if ref_path:
            self._ref_view.load_slide(ref_path, thumb_size=self._dialog_thumb_size)
        if mov_path:
            self._mov_view.load_slide(mov_path, thumb_size=self._dialog_thumb_size)
        self._load_moving_feature_overlay()
        # Re-evaluate button states now that thumbnails may be loaded
        self._update_action_states()
        self._load_landmarks_from_db()
        self._load_saved_warp_metadata()
        # Auto-fit so TRE and µm values appear immediately on re-open
        if len(self._ref_pts) >= 3:
            self._fit_current(show_fold_warning=False)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # ---- top: two pick views ----
        splitter = QSplitter(Qt.Orientation.Horizontal)

        ref_box = QGroupBox("Reference WSI")
        ref_layout = QVBoxLayout(ref_box)
        ref_name = Path(self._ref_path).name if self._ref_path else "—"
        self._ref_name_lbl = QLabel(ref_name)
        self._ref_name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ref_name_lbl.setStyleSheet("font-weight: bold; color: black;")
        self._ref_hint = QLabel("Click to place reference point")
        self._ref_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ref_view = _LandmarkView("Reference")
        ref_layout.addWidget(self._ref_name_lbl)
        ref_layout.addWidget(self._ref_hint)
        ref_layout.addWidget(self._ref_view)
        splitter.addWidget(ref_box)

        mov_box = QGroupBox("Moving WSI")
        mov_layout = QVBoxLayout(mov_box)
        mov_name = Path(self._mov_path).name if self._mov_path else "—"
        self._mov_name_lbl = QLabel(mov_name)
        self._mov_name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._mov_name_lbl.setStyleSheet("font-weight: bold; color: black;")
        self._mov_hint = QLabel("(Place reference point first)")
        self._mov_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._mov_view = _LandmarkView("Moving")
        mov_layout.addWidget(self._mov_name_lbl)
        mov_layout.addWidget(self._mov_hint)
        mov_layout.addWidget(self._mov_view)
        splitter.addWidget(mov_box)

        root.addWidget(splitter, stretch=3)

        # ---- landmark table + moving classes ----
        lower_row = QHBoxLayout()

        table_box = QGroupBox("Landmark Points")
        table_layout = QVBoxLayout(table_box)
        self._table = QTableWidget(0, 8)
        self._table.setHorizontalHeaderLabels(
            ["Status", "Ref X", "Ref Y", "Mov X", "Mov Y", "TRE (px)", "Detector", "NCC"]
        )
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(70)
        self._table.setColumnWidth(0, 90)
        self._table.setColumnWidth(6, 150)
        header.setToolTip(
            "Suggested points are shown separately from confirmed landmarks.\n\n"
            "Only confirmed landmarks participate in TRE, Fit TPS and Apply & Save.\n\n"
            "Detector shows descriptor-based matching confidence, NCC shows local patch confirmation."
        )
        self._table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setMaximumHeight(220)
        table_layout.addWidget(self._table)
        lower_row.addWidget(table_box, stretch=5)

        self._class_panel = LayerControlsPanel(classes_only=True)
        self._class_panel.setMinimumWidth(280)
        self._class_panel.setMaximumWidth(380)
        lower_row.addWidget(self._class_panel, stretch=2)
        root.addLayout(lower_row)

        self._tre_info_lbl = QLabel(
            "TRE (px): Leave-One-Out error for confirmed landmarks only. "
            "Suggested points are preview candidates and do not affect TPS until accepted."
        )
        self._tre_info_lbl.setStyleSheet("color: gray; font-size: 10px;")
        self._tre_info_lbl.setWordWrap(True)
        root.addWidget(self._tre_info_lbl)

        # ---- zoom sync checkbox ----
        zoom_row = QHBoxLayout()
        self._zoom_together_chk = QCheckBox("Zoom Together")
        self._zoom_together_chk.setChecked(True)
        self._zoom_together_chk.setToolTip(
            "Synchronize zoom level between Reference and Moving panels"
        )
        self._zoom_together_chk.toggled.connect(self._on_zoom_together_toggled)
        zoom_row.addWidget(self._zoom_together_chk)
        zoom_row.addStretch()
        root.addLayout(zoom_row)

        # ---- action row ----
        action_row = QHBoxLayout()

        self._pick_ref_btn = QPushButton("Pick Ref Point")
        self._pick_ref_btn.setCheckable(True)
        self._pick_ref_btn.setToolTip("Click in the Reference view to place a control point")
        self._pick_ref_btn.toggled.connect(self._on_pick_ref_toggled)
        action_row.addWidget(self._pick_ref_btn)

        self._pick_mov_btn = QPushButton("Pick Mov Point")
        self._pick_mov_btn.setCheckable(True)
        self._pick_mov_btn.setEnabled(False)
        self._pick_mov_btn.setToolTip("Click in the Moving view to pair with the pending ref point")
        self._pick_mov_btn.toggled.connect(self._on_pick_mov_toggled)
        action_row.addWidget(self._pick_mov_btn)

        self._suggest_sets_btn = QPushButton("Suggest Point Sets (TRE LOO)")
        self._suggest_sets_btn.clicked.connect(self._on_suggest_point_sets)
        self._suggest_sets_btn.setEnabled(False)
        self._suggest_sets_btn.setToolTip(
            "Generate multiple suggestion sets and rank them with TRE (LOO)."
        )
        action_row.addWidget(self._suggest_sets_btn)

        self._grid_ncc_btn = QPushButton("Auto Grid NCC")
        self._grid_ncc_btn.clicked.connect(self._on_auto_grid_ncc)
        self._grid_ncc_btn.setEnabled(False)
        self._grid_ncc_btn.setToolTip(
            "Place a regular grid of candidates on the moving slide, predict reference\n"
            "positions using the affine matrix M, then refine with NCC template matching.\n"
            "Requires a confirmed rough alignment (affine M)."
        )
        action_row.addWidget(self._grid_ncc_btn)

        self._accept_selected_btn = QPushButton("Accept Selected")
        self._accept_selected_btn.clicked.connect(self._on_accept_selected)
        action_row.addWidget(self._accept_selected_btn)

        self._accept_all_btn = QPushButton("Accept All Suggested")
        self._accept_all_btn.clicked.connect(self._on_accept_all_suggested)
        action_row.addWidget(self._accept_all_btn)

        self._del_btn = QPushButton("Delete Selected")
        self._del_btn.clicked.connect(self._on_delete_selected)
        action_row.addWidget(self._del_btn)

        self._clear_all_btn = QPushButton("Clear All")
        self._clear_all_btn.setToolTip(
            "Remove current landmarks and suggested points; saved TPS data is cleared only for confirmed landmarks"
        )
        self._clear_all_btn.clicked.connect(self._on_clear_all)
        action_row.addWidget(self._clear_all_btn)

        action_row.addStretch()

        reg_label = QLabel("Regularization:")
        self._reg_spin = QDoubleSpinBox()
        self._reg_spin.setRange(0.0, 1000.0)
        self._reg_spin.setDecimals(4)
        self._reg_spin.setSingleStep(0.001)
        self._reg_spin.setValue(0.0)
        self._reg_spin.setToolTip(
            "TPS bending-energy weight λ (0 = exact interpolation)"
        )
        action_row.addWidget(reg_label)
        action_row.addWidget(self._reg_spin)

        self._refine_btn = QPushButton("Auto-Refine (NCC)")
        self._refine_btn.setToolTip(
            "Refine confirmed landmark positions using normalized cross-correlation"
        )
        self._refine_btn.clicked.connect(self._on_auto_refine)
        action_row.addWidget(self._refine_btn)

        self._fit_btn = QPushButton("Fit TPS")
        self._fit_btn.clicked.connect(self._on_fit_tps)
        action_row.addWidget(self._fit_btn)

        self._auto_lambda_btn = QPushButton("Auto-λ (CV)")
        self._auto_lambda_btn.setToolTip(
            "Cross-validation λ selection:\n"
            "Evaluates 6 regularization candidates via LOO TRE and recommends the best one.\n"
            "Requires at least 4 confirmed landmarks."
        )
        self._auto_lambda_btn.clicked.connect(self._on_auto_lambda)
        self._auto_lambda_btn.setEnabled(False)
        action_row.addWidget(self._auto_lambda_btn)

        self._clean_outliers_btn = QPushButton("Clean Outliers")
        self._clean_outliers_btn.setToolTip(
            "Iteratively remove confirmed landmarks whose LOO TRE exceeds\n"
            "2× the median LOO TRE. Stops when no more outliers are found\n"
            "or the set reaches the minimum safe size (4 landmarks).\n"
            "Requires at least 4 confirmed landmarks."
        )
        self._clean_outliers_btn.clicked.connect(self._on_clean_outliers)
        self._clean_outliers_btn.setEnabled(False)
        action_row.addWidget(self._clean_outliers_btn)

        root.addLayout(action_row)

        tre_row = QHBoxLayout()
        tre_row.addStretch()
        self._tre_label = QLabel("TRE (LOO): —")
        self._tre_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tre_font = self._tre_label.font()
        tre_font.setBold(True)
        tre_font.setPointSize(max(tre_font.pointSize() + 3, 12))
        self._tre_label.setFont(tre_font)
        self._tre_label.setMinimumWidth(260)
        self._apply_tre_label_style(None)
        tre_row.addWidget(self._tre_label)
        root.addLayout(tre_row)

        self._fold_warning_lbl = QLabel("")
        self._fold_warning_lbl.setWordWrap(True)
        self._fold_warning_lbl.setStyleSheet(
            "QLabel { "
            "color: #7a2e00; background-color: #fff1cc; border: 1px solid #e0a040; "
            "border-radius: 4px; padding: 6px; font-weight: bold; }"
        )
        self._fold_warning_lbl.hide()
        root.addWidget(self._fold_warning_lbl)

        # ---- dialog buttons ----
        btn_box = QDialogButtonBox()
        self._apply_btn = btn_box.addButton(
            "Apply && Save", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._apply_btn.setEnabled(False)
        btn_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        btn_box.accepted.connect(self._on_apply_save)
        btn_box.rejected.connect(self.reject)
        root.addWidget(btn_box)

        # Wire pick views
        self._ref_view.point_picked.connect(self._on_ref_point_picked)
        self._mov_view.point_picked.connect(self._on_mov_point_picked)

        # Wire zoom sync
        self._ref_view.zoom_changed.connect(self._on_ref_zoom_changed)
        self._mov_view.zoom_changed.connect(self._on_mov_zoom_changed)

        # Wire table row click -> center on landmark
        self._table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self._reg_spin.valueChanged.connect(self._on_regularization_changed)
        self._class_panel.class_visibility_changed.connect(self._on_moving_class_visibility_changed)
        self._class_panel.all_classes_visibility_changed.connect(self._on_all_moving_classes_visibility_changed)
        self._class_panel.class_clicked.connect(self._on_moving_class_clicked)
        self._update_action_states()

    # ------------------------------------------------------------------
    # Zoom sync
    # ------------------------------------------------------------------

    def _on_zoom_together_toggled(self, checked: bool) -> None:
        if checked:
            self._mov_view.sync_zoom(self._ref_view.current_zoom_ratio())

    def _on_ref_zoom_changed(self, zoom_ratio: float) -> None:
        if self._zoom_together_chk.isChecked():
            self._mov_view.sync_zoom(zoom_ratio)

    def _on_mov_zoom_changed(self, zoom_ratio: float) -> None:
        if self._zoom_together_chk.isChecked():
            self._ref_view.sync_zoom(zoom_ratio)

    def _on_table_selection_changed(self) -> None:
        """Center both views on the selected landmark pair at a fixed zoom."""
        selected_rows = self._selected_row_descriptors()
        self._refresh_markers()
        if not selected_rows:
            self._update_action_states()
            return
        row_kind, row_index = selected_rows[0]
        if row_kind == "confirmed":
            rx, ry = self._ref_pts[row_index]
            mx, my = self._mov_pts[row_index]
        else:
            pair = self._suggested_pairs[row_index]
            rx, ry = pair.ref_xy_fullres
            mx, my = pair.mov_xy_fullres
        self._center_view_on(self._ref_view, rx, ry)
        self._center_view_on(self._mov_view, mx, my)
        self._ref_view.set_selected_marker(rx / self._ref_view._scale_x, ry / self._ref_view._scale_y)
        self._mov_view.set_selected_marker(mx / self._mov_view._scale_x, my / self._mov_view._scale_y)
        self._update_action_states()

    @staticmethod
    def _center_view_on(view: "_LandmarkView", full_x: float, full_y: float) -> None:
        """Reset zoom to fit, then zoom in ~8x centred on (full_x, full_y)."""
        scene_x = full_x / view._scale_x
        scene_y = full_y / view._scale_y
        # First fit everything in view
        view.fitInView(view._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        # Then zoom to show a 128-px-wide window around the point
        target_scene_size = max(view._scale_x, view._scale_y) * 128
        view_w = view.viewport().width() or 400
        view_h = view.viewport().height() or 300
        zoom = min(view_w, view_h) / max(target_scene_size, 1)
        view.resetTransform()
        view.scale(zoom, zoom)
        view.centerOn(scene_x, scene_y)

    def _table_rows(self) -> list[tuple[str, int]]:
        rows = [("confirmed", idx) for idx in range(len(self._ref_pts))]
        rows.extend(("suggested", idx) for idx in range(len(self._suggested_pairs)))
        return rows

    def _selected_row_descriptors(self) -> list[tuple[str, int]]:
        descriptors = []
        table_rows = self._table_rows()
        for model_index in self._table.selectionModel().selectedRows():
            row = model_index.row()
            if 0 <= row < len(table_rows):
                descriptors.append(table_rows[row])
        descriptors.sort(key=lambda item: item[1])
        return descriptors

    def _create_busy_progress_dialog(self, text: str) -> QProgressDialog:
        progress = QProgressDialog(text, "", 0, 0, self)
        progress.setWindowTitle("Suggest Points")
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        return progress

    def _update_busy_progress_dialog(self, progress: QProgressDialog, text: str) -> None:
        progress.setLabelText(text)
        progress.repaint()
        QApplication.processEvents()

    def _format_suggest_summary(self, summary: dict) -> str:
        lines = [
            f"Detector used: {summary.get('detector_used', '?')}",
            f"Matched features: {summary.get('matched_features', 0)}",
            f"RANSAC inliers: {summary.get('ransac_inliers', 0)}",
            f"Final suggested points: {summary.get('final_suggested_points', 0)}",
            f"Retry used: {'yes' if summary.get('retry_used') else 'no'}",
            f"Mean NCC: {float(summary.get('mean_ncc', 0.0)):.3f}",
        ]
        if summary.get('working_thumb_size'):
            lines.append(f"Working thumbnail: {summary['working_thumb_size']} px")
        return "\n".join(lines)

    def _format_suggest_sets_summary(self, summary: dict, *, selected_set_name: str) -> str:
        lines = [
            f"Selected set: {selected_set_name}",
            f"Generated sets: {summary.get('generated_sets', 0)} / {summary.get('attempted_presets', 0)}",
        ]
        if summary.get("best_tre_loo_mean") is not None:
            lines.append(f"Best TRE (LOO): {float(summary['best_tre_loo_mean']):.2f} px")
        if summary.get("best_tre_loo_p90") is not None:
            lines.append(f"Best TRE p90: {float(summary['best_tre_loo_p90']):.2f} px")
        failed = summary.get("failed_presets") or []
        if failed:
            lines.append(f"Failed presets: {len(failed)}")
        return "\n".join(lines)

    def _pick_suggested_set(self, suggested_sets: Sequence[Any]) -> Any | None:
        picker = _SuggestSetPickerDialog(suggested_sets, self)
        if picker.exec() != QDialog.DialogCode.Accepted:
            return None
        selected_index = picker.selected_index()
        if selected_index is None:
            return None
        return suggested_sets[selected_index]

    @staticmethod
    def _build_landmark_signature(
        ref_pts: Sequence[tuple[float, float]],
        mov_pts: Sequence[tuple[float, float]],
    ) -> tuple[tuple[float, float, float, float], ...]:
        return tuple(
            (
                float(ref_xy[0]),
                float(ref_xy[1]),
                float(mov_xy[0]),
                float(mov_xy[1]),
            )
            for ref_xy, mov_xy in zip(ref_pts, mov_pts)
        )

    def _build_current_landmark_signature(self) -> tuple[tuple[float, float, float, float], ...]:
        return self._build_landmark_signature(self._ref_pts, self._mov_pts)

    def _capture_selected_set_context(self, selected_set: Any) -> None:
        suggestions = list(getattr(selected_set, "suggestions", []))
        ref_pts = [tuple(map(float, item.ref_xy_fullres)) for item in suggestions]
        mov_pts = [tuple(map(float, item.mov_xy_fullres)) for item in suggestions]
        self._selected_set_signature = self._build_landmark_signature(ref_pts, mov_pts)
        self._selected_set_metrics = {
            "set_name": str(getattr(selected_set, "name", "")) or None,
            "detector_name": str(getattr(selected_set, "detector_name", "")) or "manual",
            "mean_ncc": getattr(selected_set, "mean_ncc", None),
            "inliers": getattr(selected_set, "ransac_inliers", None),
            "thumb_size": getattr(selected_set, "working_thumb_size", None),
            "tre_loo_mean": getattr(selected_set, "tre_loo_mean", None),
            "tre_loo_p90": getattr(selected_set, "tre_loo_p90", None),
        }

    def _load_moving_feature_overlay(self) -> None:
        try:
            classes = list(self.pm.get_wsi_classes(self.moving_wsi_id) or [])
            features = list(self.pm.get_features_as_dicts(self.moving_wsi_id) or [])
        except Exception as exc:
            log.warning("Could not load moving feature overlay for WSI %s: %s", self.moving_wsi_id, exc)
            classes = []
            features = []

        features_by_class: dict[str, list[dict[str, Any]]] = {}
        for feature in features:
            class_name = str(feature.get("class_name") or "Unknown")
            features_by_class.setdefault(class_name, []).append(feature)

        normalized_classes: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for cls in classes:
            class_name = str(cls.get("name") or "Unknown")
            color = cls.get("color") or [128, 128, 128]
            normalized_classes.append({"name": class_name, "color": color})
            seen_names.add(class_name)
        for class_name, items in features_by_class.items():
            if class_name in seen_names:
                continue
            color = next((item.get("color_rgb") for item in items if item.get("color_rgb")), [128, 128, 128])
            normalized_classes.append({"name": class_name, "color": color})

        if normalized_classes:
            self._moving_class_visibility = {
                class_name: bool(self._moving_class_visibility.get(class_name, True))
                for class_name in [str(item["name"]) for item in normalized_classes]
            }
        else:
            self._moving_class_visibility = {}

        self._moving_feature_classes = normalized_classes
        self._moving_features_by_class = features_by_class
        classes_payload = [
            {
                "name": item["name"],
                "color": item.get("color") or [128, 128, 128],
                "visible": bool(self._moving_class_visibility.get(str(item["name"]), True)),
            }
            for item in self._moving_feature_classes
        ]
        self._class_panel.update_classes(classes_payload)
        self._class_panel.set_enabled(bool(classes_payload))
        self._class_panel.set_classes_list_enabled(bool(classes_payload))
        self._mov_view.set_feature_overlay(
            self._moving_feature_classes,
            self._moving_features_by_class,
            self._moving_class_visibility,
        )

    def _on_moving_class_visibility_changed(self, class_name: str, visible: bool) -> None:
        self._moving_class_visibility[str(class_name)] = bool(visible)
        self._mov_view.set_feature_class_visibility(class_name, visible)
        if not visible:
            self._mov_view.highlight_feature_class(None)

    def _on_all_moving_classes_visibility_changed(self, visible: bool) -> None:
        for item in self._moving_feature_classes:
            self._moving_class_visibility[str(item["name"])] = bool(visible)
        self._mov_view.set_all_feature_classes_visibility(visible)
        if not visible:
            self._mov_view.highlight_feature_class(None)

    def _on_moving_class_clicked(self, class_name: str) -> None:
        if not self._moving_class_visibility.get(str(class_name), False):
            self._mov_view.highlight_feature_class(None)
            return
        self._class_panel.set_class_objects_count(
            len(self._moving_features_by_class.get(str(class_name), []))
        )
        self._mov_view.highlight_feature_class(class_name)

    # ------------------------------------------------------------------
    # DB load/save
    # ------------------------------------------------------------------

    def _load_landmarks_from_db(self) -> None:
        """Load existing WsiLandmark rows for this moving WSI."""
        try:
            from ...db import models as m
            rows = (
                self.pm.db.query(m.WsiLandmark)
                .filter_by(
                    moving_wsi_id=self.moving_wsi_id,
                    ref_wsi_id=self.ref_wsi_id,
                )
                .order_by(m.WsiLandmark.order_idx)
                .all()
            )
            for row in rows:
                self._ref_pts.append((row.ref_x, row.ref_y))
                self._mov_pts.append((row.mov_x, row.mov_y))
            if rows:
                self._has_saved_alignment = True
            self._refresh_table()
            self._refresh_markers()
            self._update_action_states()
        except Exception as exc:
            log.warning("Could not load landmarks from DB: %s", exc)

    def _load_saved_warp_metadata(self) -> None:
        """Restore saved regularization for the active reference/moving pair."""
        try:
            from ...db import models as m

            row = (
                self.pm.db.query(m.WsiTpsWarpField)
                .filter_by(moving_wsi_id=self.moving_wsi_id, ref_wsi_id=self.ref_wsi_id)
                .first()
            )
            if row is not None:
                self._has_saved_alignment = True
                self._reg_spin.setValue(float(row.regularization))
            self._update_action_states()
        except Exception as exc:
            log.warning("Could not load saved TPS metadata: %s", exc)

    def _save_landmarks_to_db(self, *, commit: bool = True) -> None:
        """Persist current landmark list to ``wsi_landmarks`` table."""
        from ...db import models as m

        # Delete existing rows for this WSI
        self.pm.db.query(m.WsiLandmark).filter_by(
            moving_wsi_id=self.moving_wsi_id,
            ref_wsi_id=self.ref_wsi_id,
        ).delete(synchronize_session=False)

        # Insert fresh rows
        for idx, ((rx, ry), (mx, my)) in enumerate(
            zip(self._ref_pts, self._mov_pts)
        ):
            row = m.WsiLandmark(
                moving_wsi_id=self.moving_wsi_id,
                ref_wsi_id=self.ref_wsi_id,
                ref_x=float(rx),
                ref_y=float(ry),
                mov_x=float(mx),
                mov_y=float(my),
                order_idx=idx,
            )
            self.pm.db.add(row)
        if commit:
            self.pm.db.commit()
        log.info(
            "Saved %d landmarks for wsi_id=%d", len(self._ref_pts), self.moving_wsi_id
        )

    def _save_warp_field_to_db(self, wf, *, commit: bool = True) -> None:
        """Persist serialized TPSWarpField to ``wsi_tps_warp_fields`` table."""
        from ...db import models as m

        existing = (
            self.pm.db.query(m.WsiTpsWarpField)
            .filter_by(moving_wsi_id=self.moving_wsi_id, ref_wsi_id=self.ref_wsi_id)
            .first()
        )
        data = wf.to_dict()
        if existing is not None:
            existing.set_warp_data(data)
            existing.n_landmarks = wf.n_landmarks
            existing.regularization = wf.regularization
            existing.ref_wsi_id = self.ref_wsi_id
        else:
            row = m.WsiTpsWarpField(
                moving_wsi_id=self.moving_wsi_id,
                ref_wsi_id=self.ref_wsi_id,
                n_landmarks=wf.n_landmarks,
                regularization=wf.regularization,
            )
            row.set_warp_data(data)
            self.pm.db.add(row)
        if commit:
            self.pm.db.commit()
        log.info(
            "Saved TPS warp field for moving_wsi_id=%d (%d landmarks)",
            self.moving_wsi_id, wf.n_landmarks,
        )

    def _delete_warp_field_from_db(self, *, commit: bool = True) -> None:
        """Delete any saved TPS warp field for this reference/moving pair."""
        from ...db import models as m

        self.pm.db.query(m.WsiTpsWarpField).filter_by(
            moving_wsi_id=self.moving_wsi_id,
            ref_wsi_id=self.ref_wsi_id,
        ).delete(synchronize_session=False)
        if commit:
            self.pm.db.commit()

    def _save_selected_landmark_set_metrics_to_db(
        self,
        *,
        set_name: str | None,
        points_count: int,
        tre_loo_mean: float | None,
        tre_loo_p90: float | None,
        mean_ncc: float | None,
        inliers: int | None,
        detector_name: str,
        thumb_size: int | None,
        stats_source: str,
        commit: bool = True,
    ) -> None:
        from ...db import models as m

        row = (
            self.pm.db.query(m.WsiSelectedLandmarkSetMetric)
            .filter_by(
                moving_wsi_id=self.moving_wsi_id,
                ref_wsi_id=self.ref_wsi_id,
            )
            .first()
        )
        if row is None:
            row = m.WsiSelectedLandmarkSetMetric(
                moving_wsi_id=self.moving_wsi_id,
                ref_wsi_id=self.ref_wsi_id,
            )
            self.pm.db.add(row)

        row.set_name = set_name
        row.points_count = int(points_count)
        row.tre_loo_mean = None if tre_loo_mean is None else float(tre_loo_mean)
        row.tre_loo_p90 = None if tre_loo_p90 is None else float(tre_loo_p90)
        row.mean_ncc = None if mean_ncc is None else float(mean_ncc)
        row.inliers = None if inliers is None else int(inliers)
        row.detector_name = str(detector_name)
        row.thumb_size = None if thumb_size is None else int(thumb_size)
        row.stats_source = str(stats_source)

        if commit:
            self.pm.db.commit()

    def _delete_selected_landmark_set_metrics_from_db(self, *, commit: bool = True) -> None:
        from ...db import models as m

        self.pm.db.query(m.WsiSelectedLandmarkSetMetric).filter_by(
            moving_wsi_id=self.moving_wsi_id,
            ref_wsi_id=self.ref_wsi_id,
        ).delete(synchronize_session=False)
        if commit:
            self.pm.db.commit()

    def _current_fit_signature(self) -> tuple:
        return (
            tuple((float(x), float(y)) for x, y in self._ref_pts),
            tuple((float(x), float(y)) for x, y in self._mov_pts),
            round(float(self._reg_spin.value()), 8),
        )

    def _clear_fold_warning(self) -> None:
        self._last_jacobian_stats = None
        self._fold_warning_lbl.clear()
        self._fold_warning_lbl.setToolTip("")
        self._fold_warning_lbl.hide()

    def _invalidate_fit_state(self) -> None:
        self._last_tre = None
        self._last_loo_dists = None
        self._last_fit_signature = None
        self._tre_label.setText("TRE (LOO): —")
        self._apply_tre_label_style(None)
        self._tre_label.setToolTip("")
        self._clear_fold_warning()
        self._update_action_states()

    def _apply_tre_label_style(self, tre_value: float | None) -> None:
        if tre_value is None:
            fg = "#24323d"
            bg = "#eef3f7"
            border = "#c8d3dc"
        elif tre_value <= 25.0:
            fg = "#0f5132"
            bg = "#dff3e8"
            border = "#7cc79a"
        elif tre_value <= 75.0:
            fg = "#7a4b00"
            bg = "#fff1cc"
            border = "#e0b35c"
        else:
            fg = "#842029"
            bg = "#f8d7da"
            border = "#d88a92"
        self._tre_label.setStyleSheet(
            "QLabel {"
            f"color: {fg};"
            f"background-color: {bg};"
            f"border: 1px solid {border};"
            "border-radius: 6px;"
            "padding: 8px 12px;"
            "font-weight: 700;"
            "}"
        )

    def _update_action_states(self) -> None:
        n_confirmed = len(self._ref_pts)
        n_suggested = len(self._suggested_pairs)
        can_fit = n_confirmed >= 3
        can_clear_saved = n_confirmed > 0 or n_suggested > 0 or self._has_saved_alignment
        has_selected_suggested = any(kind == "suggested" for kind, _ in self._selected_row_descriptors())
        has_confirmed_rough_alignment = self._initial_affine_fullres is not None
        has_slide_paths = bool(self._ref_path and self._mov_path)
        can_suggest = bool(has_confirmed_rough_alignment and has_slide_paths)
        self._apply_btn.setEnabled(can_fit or (n_confirmed == 0 and n_suggested == 0 and self._has_saved_alignment))
        self._fit_btn.setEnabled(can_fit)
        self._auto_lambda_btn.setEnabled(n_confirmed >= 4)
        self._clean_outliers_btn.setEnabled(n_confirmed >= 4)
        self._refine_btn.setEnabled(n_confirmed > 0)
        self._del_btn.setEnabled((n_confirmed + n_suggested) > 0)
        self._clear_all_btn.setEnabled(can_clear_saved)
        self._accept_selected_btn.setEnabled(has_selected_suggested)
        self._accept_all_btn.setEnabled(n_suggested > 0)
        self._suggest_sets_btn.setEnabled(can_suggest)
        if can_suggest:
            self._suggest_sets_btn.setToolTip(
                "Generate multiple suggestion sets and rank them using TRE (LOO)."
            )
        elif not has_confirmed_rough_alignment:
            self._suggest_sets_btn.setToolTip(
                "Disabled: Save Manual Alignment first to confirm rough alignment before suggesting landmarks."
            )
        else:
            self._suggest_sets_btn.setToolTip(
                "Disabled: Slide paths are not available for landmark suggestion."
            )

        can_grid_ncc = bool(
            has_confirmed_rough_alignment
            and self._ref_view._thumb_arr is not None
            and self._mov_view._thumb_arr is not None
        )
        self._grid_ncc_btn.setEnabled(can_grid_ncc)
        if not can_grid_ncc:
            if not has_confirmed_rough_alignment:
                self._grid_ncc_btn.setToolTip(
                    "Disabled: Save Manual Alignment first to confirm rough alignment (affine M)."
                )
            else:
                self._grid_ncc_btn.setToolTip(
                    "Disabled: Slide thumbnails not yet loaded."
                )

    def _on_regularization_changed(self, _value: float) -> None:
        self._invalidate_fit_state()
        self._refresh_table()

    def _update_fold_risk(self, wf, *, show_message: bool, fit_signature: tuple) -> None:
        from ...logic.visual_qa import compute_tps_jacobian_stats

        stats = compute_tps_jacobian_stats(
            wf,
            ref_width=self._ref_slide_width,
            ref_height=self._ref_slide_height,
        )
        self._last_jacobian_stats = stats
        if not stats:
            self._clear_fold_warning()
            return

        if not stats.get("has_folds", False):
            self._clear_fold_warning()
            return

        msg = (
            "Fold risk in landmark ROI preview: "
            f"{stats['n_fold']} pixels ({stats['pct_fold']:.2f}%) with J ≤ 0."
        )
        tooltip = (
            "Jacobian preview over landmark ROI\n"
            f"ROI: {stats['roi_width']}x{stats['roi_height']} px at "
            f"({stats['roi_origin_x']}, {stats['roi_origin_y']})\n"
            f"Sampling step: {stats['roi_step_px']} px\n"
            f"Mean J: {stats['mean_j']:.4f}  Min J: {stats['min_j']:.4f}  "
            f"Max J: {stats['max_j']:.4f}"
        )
        self._fold_warning_lbl.setText(msg)
        self._fold_warning_lbl.setToolTip(tooltip)
        self._fold_warning_lbl.show()

        if show_message and fit_signature != self._last_fold_warning_signature:
            QMessageBox.warning(
                self,
                "Topology Inversions Detected",
                f"{stats['n_fold']} fold pixels detected ({stats['pct_fold']:.2f}%) "
                "in the landmark ROI preview.\n"
                "The TPS deformation field contains topology inversions. "
                "Consider adding more landmarks or increasing regularization.",
            )
            self._last_fold_warning_signature = fit_signature

    # ------------------------------------------------------------------
    # Picking logic
    # ------------------------------------------------------------------

    def _on_pick_ref_toggled(self, checked: bool) -> None:
        self._ref_view.set_picking(checked)
        if checked:
            self._pick_mov_btn.setChecked(False)
            self._ref_hint.setText("⬇ Click in the Reference image to place a point")
        else:
            self._ref_hint.setText("Click 'Pick Ref Point' to add a reference point")

    def _on_pick_mov_toggled(self, checked: bool) -> None:
        self._mov_view.set_picking(checked)
        if checked:
            self._pick_ref_btn.setChecked(False)
            self._mov_hint.setText("⬇ Click in the Moving image to place a point")
        else:
            self._mov_hint.setText("(Place reference point first)")

    def _on_ref_point_picked(self, x: float, y: float) -> None:
        """User clicked in the reference view."""
        self._pending_ref = (x, y)
        self._pick_ref_btn.setChecked(False)
        # Show pending marker immediately in ref view
        scene_x = x / self._ref_view._scale_x
        scene_y = y / self._ref_view._scale_y
        self._ref_view.add_pending_marker(scene_x, scene_y)
        # Auto-activate moving picking
        self._pick_mov_btn.setEnabled(True)
        self._pick_mov_btn.setChecked(True)
        self._ref_hint.setText(f"Ref point set: ({x:.1f}, {y:.1f}) — now pick moving point")
        self._mov_hint.setText("⬇ Click in the Moving image to complete the pair")

    def _on_mov_point_picked(self, x: float, y: float) -> None:
        """User clicked in the moving view — completes a pair."""
        if self._pending_ref is None:
            return
        self._ref_pts.append(self._pending_ref)
        self._mov_pts.append((x, y))
        self._pending_ref = None
        self._invalidate_fit_state()
        self._pick_mov_btn.setChecked(False)
        self._pick_mov_btn.setEnabled(False)
        self._mov_hint.setText("(Place reference point first)")
        self._ref_hint.setText("Click 'Pick Ref Point' to add a reference point")
        self._refresh_table()
        self._refresh_markers()  # clears pending marker and redraws all confirmed markers

    def _accept_suggested_rows(self, row_indices: List[int]) -> None:
        if not row_indices:
            return
        for row_index in sorted(set(row_indices)):
            pair = self._suggested_pairs[row_index]
            self._ref_pts.append(tuple(map(float, pair.ref_xy_fullres)))
            self._mov_pts.append(tuple(map(float, pair.mov_xy_fullres)))
        for row_index in sorted(set(row_indices), reverse=True):
            self._suggested_pairs.pop(row_index)
        self._invalidate_fit_state()
        self._refresh_table()
        self._refresh_markers()

    def _on_accept_selected(self) -> None:
        row_indices = [idx for kind, idx in self._selected_row_descriptors() if kind == "suggested"]
        self._accept_suggested_rows(row_indices)

    def _on_accept_all_suggested(self) -> None:
        self._accept_suggested_rows(list(range(len(self._suggested_pairs))))

    # DEPRECATED TODO: remove after Suggest Point Sets fully replaces this flow.
    def _on_suggest_points(self) -> None:
        if self._initial_affine_fullres is None:
            QMessageBox.information(
                self,
                "Suggest Points",
                "Save Manual Alignment first to confirm rough alignment before suggesting landmarks.",
            )
            return
        if not self._ref_path or not self._mov_path:
            QMessageBox.warning(self, "Suggest Points", "Slide paths are not available for landmark suggestion.")
            return

        from ...logic.landmark_suggester import suggest_landmarks

        ref_cache_dir = None
        mov_cache_dir = None
        feature_cache_manager = getattr(self.pm, "feature_cache_manager", None)
        if feature_cache_manager is not None:
            ref_cache_dir = feature_cache_manager.get_wsi_cache_dir(self.ref_wsi_id)
            mov_cache_dir = feature_cache_manager.get_wsi_cache_dir(self.moving_wsi_id)

        summary: dict = {}
        progress = self._create_busy_progress_dialog("Preparing Suggest Points?")
        progress.show()
        self._update_busy_progress_dialog(progress, "Preparing Suggest Points?")
        try:
            suggestions = suggest_landmarks(
                self._ref_path,
                self._mov_path,
                initial_affine_fullres=self._initial_affine_fullres,
                confirmed_ref_pts=self._ref_pts,
                confirmed_mov_pts=self._mov_pts,
                ref_cache_dir=ref_cache_dir,
                mov_cache_dir=mov_cache_dir,
                summary=summary,
                status_cb=lambda text: self._update_busy_progress_dialog(progress, text),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Suggest Points", f"Failed to suggest landmarks:\n{exc}")
            return
        finally:
            progress.close()
            progress.deleteLater()

        if not suggestions:
            reason = summary.get("reason") or "No features or overlap suitable for landmark suggestion were found."
            QMessageBox.information(
                self,
                "Suggest Points",
                f"No suggestions were created.\n\nReason: {reason}",
            )
            return

        self._suggested_pairs = suggestions
        self._suggested_sets = []
        self._selected_set_metrics = None
        self._selected_set_signature = None
        self._refresh_table()
        self._refresh_markers()
        self._update_action_states()
        QMessageBox.information(
            self,
            "Suggest Points",
            self._format_suggest_summary(summary),
        )

    def _on_suggest_point_sets(self) -> None:
        if self._initial_affine_fullres is None:
            QMessageBox.information(
                self,
                "Suggest Point Sets",
                "Save Manual Alignment first to confirm rough alignment before suggesting landmarks.",
            )
            return
        if not self._ref_path or not self._mov_path:
            QMessageBox.warning(self, "Suggest Point Sets", "Slide paths are not available for landmark suggestion.")
            return

        from ...logic.landmark_suggester import suggest_landmark_sets

        ref_cache_dir = None
        mov_cache_dir = None
        feature_cache_manager = getattr(self.pm, "feature_cache_manager", None)
        if feature_cache_manager is not None:
            ref_cache_dir = feature_cache_manager.get_wsi_cache_dir(self.ref_wsi_id)
            mov_cache_dir = feature_cache_manager.get_wsi_cache_dir(self.moving_wsi_id)

        summary: dict = {}
        progress = self._create_busy_progress_dialog("Preparing Suggest Point Sets?")
        progress.show()
        self._update_busy_progress_dialog(progress, "Preparing Suggest Point Sets?")
        try:
            suggested_sets = suggest_landmark_sets(
                self._ref_path,
                self._mov_path,
                initial_affine_fullres=self._initial_affine_fullres,
                confirmed_ref_pts=self._ref_pts,
                confirmed_mov_pts=self._mov_pts,
                tps_regularization=float(self._reg_spin.value()),
                ref_cache_dir=ref_cache_dir,
                mov_cache_dir=mov_cache_dir,
                summary=summary,
                status_cb=lambda text: self._update_busy_progress_dialog(progress, text),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Suggest Point Sets", f"Failed to suggest landmark sets:\n{exc}")
            return
        finally:
            progress.close()
            progress.deleteLater()

        if not suggested_sets:
            reason = summary.get("reason") or "No suggestion sets could be generated."
            QMessageBox.information(
                self,
                "Suggest Point Sets",
                f"No suggestion sets were created.\n\nReason: {reason}",
            )
            return

        selected_set = self._pick_suggested_set(suggested_sets)
        if selected_set is None:
            return

        self._suggested_sets = list(suggested_sets)
        self._suggested_pairs = list(selected_set.suggestions)
        self._capture_selected_set_context(selected_set)
        self._refresh_table()
        self._refresh_markers()
        self._update_action_states()
        QMessageBox.information(
            self,
            "Suggest Point Sets",
            self._format_suggest_sets_summary(summary, selected_set_name=str(selected_set.name)),
        )

    def _on_delete_selected(self) -> None:
        descriptors = sorted(self._selected_row_descriptors(), key=lambda item: item[1], reverse=True)
        if not descriptors:
            return
        removed_confirmed = False
        for row_kind, row_index in descriptors:
            if row_kind == "confirmed":
                if 0 <= row_index < len(self._ref_pts):
                    self._ref_pts.pop(row_index)
                    self._mov_pts.pop(row_index)
                    removed_confirmed = True
            elif 0 <= row_index < len(self._suggested_pairs):
                self._suggested_pairs.pop(row_index)
        if removed_confirmed:
            self._invalidate_fit_state()
        else:
            self._update_action_states()
        self._refresh_table()
        self._refresh_markers()

    def _clear_saved_alignment(self) -> None:
        self._pending_ref = None
        self._pick_ref_btn.setChecked(False)
        self._pick_mov_btn.setChecked(False)
        self._pick_mov_btn.setEnabled(False)
        self._ref_pts.clear()
        self._mov_pts.clear()
        self._suggested_pairs.clear()
        self._suggested_sets.clear()
        self._selected_set_metrics = None
        self._selected_set_signature = None
        self._invalidate_fit_state()
        self._refresh_table()
        self._refresh_markers()

        try:
            self._save_landmarks_to_db(commit=False)
            self._delete_warp_field_from_db(commit=False)
            self._delete_selected_landmark_set_metrics_from_db(commit=False)
            self.pm.db.commit()
        except Exception as exc:
            self.pm.db.rollback()
            QMessageBox.critical(
                self, "DB Error", f"Failed to clear saved landmarks:\n{exc}"
            )
            return

        self._has_saved_alignment = False
        self._update_action_states()
        QMessageBox.information(
            self,
            "TPS Alignment Cleared",
            "All landmark pairs, saved TPS warp field, and landmark-set statistics were removed for this pair.",
        )
        self.tps_applied.emit(self.moving_wsi_id, self.ref_wsi_id, None)
        self.accept()

    def _on_clear_all(self) -> None:
        if not self._ref_pts and not self._suggested_pairs and not self._has_saved_alignment:
            return

        answer = QMessageBox.question(
            self,
            "Clear All Landmarks",
            "Delete all confirmed landmarks, suggested points and remove the saved TPS alignment for this pair?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if not self._ref_pts and not self._has_saved_alignment:
            self._suggested_pairs.clear()
            self._suggested_sets.clear()
            self._selected_set_metrics = None
            self._selected_set_signature = None
            self._refresh_table()
            self._refresh_markers()
            self._update_action_states()
            return
        self._clear_saved_alignment()

    # ------------------------------------------------------------------
    # TPS fitting
    # ------------------------------------------------------------------

    def _on_fit_tps(self) -> None:
        if len(self._ref_pts) < 3:
            QMessageBox.warning(
                self, "Too few landmarks",
                "At least 3 landmark pairs are required to fit TPS."
            )
            return
        wf = self._fit_current()
        if wf is None:
            return
        QApplication.restoreOverrideCursor()

    def _fit_current(self, *, show_fold_warning: bool = True):
        """Fit TPS from current point lists; return TPSWarpField or None on error."""
        from ...logic.aligners.smart_landmark_aligner import SmartLandmarkAligner
        from ...logic.warp_field import TPSWarpField

        src = np.array(self._mov_pts, dtype=np.float64)
        dst = np.array(self._ref_pts, dtype=np.float64)
        reg = self._reg_spin.value()

        try:
            aligner = SmartLandmarkAligner(
                src_pts=src, dst_pts=dst, regularization=reg
            )
            wf = aligner.fit_tps(src, dst, regularization=reg)

            # Leave-one-out TRE: for each point, fit TPS on N-1 points,
            # predict the excluded point, measure error.
            # For λ=0 the in-sample TRE is always 0 (exact interpolation).
            n = len(src)
            if n >= 4:
                loo_dists = []
                for i in range(n):
                    keep = [j for j in range(n) if j != i]
                    wf_loo = aligner.fit_tps(src[keep], dst[keep], regularization=reg)
                    predicted = wf_loo.apply_to_points(src[[i]])
                    loo_dists.append(abs(float(np.linalg.norm(predicted[0] - dst[i]))))
                tre = float(np.mean(loo_dists))
                self._last_loo_dists = loo_dists
                tre_label = f"TRE (LOO): {tre:.2f} px"
            else:
                # For exactly 3 points use in-sample (LOO not meaningful)
                loo_dists = []
                for i in range(n):
                    predicted = wf.apply_to_points(src[[i]])
                    loo_dists.append(abs(float(np.linalg.norm(predicted[0] - dst[i]))))
                tre = float(np.mean(loo_dists))
                self._last_loo_dists = loo_dists
                tre_label = f"TRE: {tre:.2f} px"

            self._last_tre = tre
            phys_suffix = self._tre_physical_suffix(tre)
            self._tre_label.setText(tre_label + phys_suffix)
            self._apply_tre_label_style(tre)
            self._tre_label.setToolTip(self._build_tre_tooltip(tre))
            self._refresh_table()
            fit_signature = self._current_fit_signature()
            self._last_fit_signature = fit_signature
            self._update_fold_risk(
                wf,
                show_message=show_fold_warning,
                fit_signature=fit_signature,
            )
            return wf
        except Exception as exc:
            log.error("TPS fitting failed: %s", exc)
            self._clear_fold_warning()
            QMessageBox.critical(self, "TPS Error", f"TPS fitting failed:\n{exc}")
            return None

    # Objective presets: (label, µm/px)
    _OBJECTIVES = [
        ("4x",  2.50),
        ("10x", 1.00),
        ("20x", 0.50),
        ("40x", 0.25),
    ]

    def _tre_physical_suffix(self, tre_fullres_px: float) -> str:
        """Return short suffix like '  ≈ 2.9 µm (20x)' for the TRE label."""
        if self._ref_mpp and self._ref_mpp > 0:
            um = tre_fullres_px * self._ref_mpp
            if self._ref_objective_label:
                return f"  ≈ {um:.1f} µm ({self._ref_objective_label})"
            best_label, best_diff = "", float("inf")
            for lbl, obj_mpp in self._OBJECTIVES:
                diff = abs(obj_mpp - self._ref_mpp)
                if diff < best_diff:
                    best_diff, best_label = diff, lbl
            obj_hint = f" ({best_label})" if best_diff < 0.4 else ""
            return f"  ≈ {um:.1f} µm{obj_hint}"
        else:
            um_40x = tre_fullres_px * 0.25
            um_4x  = tre_fullres_px * 2.50
            return f"  ≈ {um_40x:.0f}–{um_4x:.0f} µm (40x–4x)"

    def _build_tre_tooltip(self, tre_fullres_px: float) -> str:
        """Build tooltip table showing TRE in µm for standard objectives."""
        lines = [
            "TRE in physical units:",
            "Reference conversion table (same pixel TRE at nominal objectives):",
            "",
            f"  {'Objective':<10} {'µm/px':<8} {'Error':>10}",
            "  " + "─" * 32,
        ]
        for lbl, obj_mpp in self._OBJECTIVES:
            um = tre_fullres_px * obj_mpp
            marker = ""
            if self._ref_objective_label:
                marker = "  ◀ this slide" if lbl == self._ref_objective_label else ""
            elif self._ref_mpp and abs(self._ref_mpp - obj_mpp) < 0.4:
                marker = "  ◀ this slide"
            lines.append(f"  {lbl:<10} {obj_mpp:<8.2f} {um:>8.1f} µm{marker}")
        if self._ref_mpp and self._ref_mpp > 0:
            um_actual = tre_fullres_px * self._ref_mpp
            lines += [
                "",
                f"  Slide mpp X: {self._ref_mpp:.4f} µm/px",
                (
                    f"  Slide mpp Y: {self._ref_mpp_y:.4f} µm/px"
                    if self._ref_mpp_y and self._ref_mpp_y > 0
                    else "  Slide mpp Y: n/a"
                ),
                f"  Slide objective: {self._ref_objective_label or 'n/a'}",
                f"  Metadata source: {self._ref_metadata_source}",
                f"  This slide TRE: {um_actual:.2f} µm",
            ]
        else:
            lines += ["", "  (mpp not available from slide metadata)"]
        return "\n".join(lines)

    def _on_auto_refine(self) -> None:
        """Run NCC cross-image patch-matching: refine MOV point by searching
        a REF patch inside the MOV image in a local window."""
        if not self._ref_pts or not self._mov_pts:
            QMessageBox.warning(self, "Auto-Refine", "No landmark pairs to refine.")
            return

        ref_arr = self._ref_view._thumb_arr
        mov_arr = self._mov_view._thumb_arr
        if ref_arr is None or mov_arr is None:
            QMessageBox.warning(
                self, "Auto-Refine",
                "Slide thumbnails not loaded — cannot run NCC refinement."
            )
            return

        from ...logic.aligners.smart_landmark_aligner import SmartLandmarkAligner

        try:
            refined_src, _, scores, accepted = SmartLandmarkAligner.refine_landmarks_ncc(
                ref_arr,
                mov_arr,
                np.asarray(self._mov_pts, dtype=np.float64),
                np.asarray(self._ref_pts, dtype=np.float64),
                mov_scale=(self._mov_view._scale_x, self._mov_view._scale_y),
                ref_scale=(self._ref_view._scale_x, self._ref_view._scale_y),
                ref_wsi_path=self._ref_path,
                mov_wsi_path=self._mov_path,
            )
        except RuntimeError as exc:
            QMessageBox.warning(self, "Auto-Refine", str(exc))
            return

        refined_mov = [tuple(map(float, pt)) for pt in refined_src]
        shifts = [
            float(np.hypot(new_pt[0] - old_pt[0], new_pt[1] - old_pt[1]))
            for new_pt, old_pt in zip(refined_mov, self._mov_pts)
            if not np.allclose(new_pt, old_pt)
        ]
        ncc_scores = [float(score) for score, ok in zip(scores, accepted) if ok]

        self._mov_pts = refined_mov
        if shifts:
            self._invalidate_fit_state()
        self._refresh_markers()
        self._refresh_table()

        if len(self._ref_pts) >= 3 and shifts:
            self._fit_current()

        if shifts:
            mean_shift = np.mean(shifts)
            mean_ncc = np.mean(ncc_scores)
            log.info(
                "Auto-Refine NCC: %d/%d pairs refined, mean shift=%.1f full-res px, mean NCC=%.3f",
                len(shifts), len(refined_mov), mean_shift, mean_ncc,
            )
            max_shift = float(np.max(shifts))
            QMessageBox.information(
                self, "Auto-Refine complete",
                f"Refined {len(shifts)}/{len(refined_mov)} MOV points.\n"
                f"Mean shift: {mean_shift:.2f} px  |  Max shift: {max_shift:.2f} px\n"
                f"Mean NCC score: {mean_ncc:.3f}\n\n"
                "Points with low confidence were kept unchanged.",
            )
        else:
            QMessageBox.information(
                self, "Auto-Refine",
                "No points could be refined (NCC correlation < 0.20 for all pairs).\n\n"
                "This is expected when REF and MOV have very different staining.\n"
                "Place landmarks manually for best results.",
            )

    def _on_auto_grid_ncc(self) -> None:
        """Generate suggested landmarks via Grid NCC Auto-Landmarks.

        Places a regular grid on the moving slide, predicts reference positions
        using the affine matrix M, refines each candidate with NCC template
        matching, then runs iterative LOO outlier rejection.  Results are
        appended to ``self._suggested_pairs`` so the user can review and accept
        them like any other suggestion set.
        """
        if self._initial_affine_fullres is None:
            QMessageBox.information(
                self, "Auto Grid NCC",
                "Save Manual Alignment first to confirm rough alignment (affine M) "
                "before running Auto Grid NCC."
            )
            return

        ref_arr = self._ref_view._thumb_arr
        mov_arr = self._mov_view._thumb_arr
        if ref_arr is None or mov_arr is None:
            QMessageBox.warning(
                self, "Auto Grid NCC",
                "Slide thumbnails are not loaded yet — cannot run Grid NCC."
            )
            return

        from ...logic.aligners.grid_ncc_suggester import GridNccSuggester

        # Determinate progress dialog (we know total = grid_rows × grid_cols)
        grid_rows = 12
        grid_cols = 12
        total = grid_rows * grid_cols
        prog = QProgressDialog(
            "Running Grid NCC Auto-Landmarks…\n"
            f"Matching {total} grid candidates — this may take 10–30 s.",
            "Cancel", 0, total, self
        )
        prog.setWindowTitle("Auto Grid NCC")
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.setValue(0)
        prog.show()
        QApplication.processEvents()

        cancelled = [False]

        def _progress_cb(done: int, total_: int) -> None:
            if prog.wasCanceled():
                cancelled[0] = True
                return
            prog.setValue(done)
            if done % 10 == 0:
                QApplication.processEvents()

        try:
            pairs = GridNccSuggester.run(
                ref_arr,
                mov_arr,
                self._initial_affine_fullres,
                mov_scale=(self._mov_view._scale_x, self._mov_view._scale_y),
                ref_scale=(self._ref_view._scale_x, self._ref_view._scale_y),
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                progress_cb=_progress_cb,
            )
        except RuntimeError as exc:
            prog.close()
            QMessageBox.warning(self, "Auto Grid NCC", str(exc))
            return
        except Exception as exc:
            prog.close()
            QMessageBox.critical(self, "Auto Grid NCC", f"Unexpected error:\n{exc}")
            return
        finally:
            prog.close()
            prog.deleteLater()

        if cancelled[0]:
            return

        if not pairs:
            QMessageBox.information(
                self, "Auto Grid NCC",
                "No grid NCC landmarks were accepted.\n\n"
                "Try lowering ncc_min_score or improving the affine alignment first."
            )
            return

        # Append to existing suggested pairs (don't replace — allow combining)
        self._suggested_pairs.extend(pairs)
        self._refresh_table()
        self._refresh_markers()
        self._update_action_states()

        QMessageBox.information(
            self, "Auto Grid NCC",
            f"Added {len(pairs)} grid NCC landmark candidates.\n\n"
            "Review in the table, then click 'Accept All Suggested' or\n"
            "'Accept Selected' to confirm."
        )

    # ------------------------------------------------------------------
    # Cross-Validation λ selection
    # ------------------------------------------------------------------

    def _on_auto_lambda(self) -> None:
        """Run LOO cross-validation over λ candidates and let the user pick one."""
        from ...logic.warp_field import compute_loo_tre_for_lambdas, optimal_lambda

        src = np.array(self._mov_pts, dtype=np.float64)
        dst = np.array(self._ref_pts, dtype=np.float64)
        n = len(src)
        if n < 4:
            QMessageBox.information(
                self, "Auto-λ (CV)",
                "Need at least 4 confirmed landmarks for LOO cross-validation."
            )
            return

        lambdas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        prog = QProgressDialog(
            "Computing LOO TRE for 6 λ candidates…", "Cancel", 0, len(lambdas), self
        )
        prog.setWindowTitle("Auto-λ Cross-Validation")
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.setValue(0)
        prog.show()
        QApplication.processEvents()

        cancelled = [False]

        def _cb(done: int, total: int) -> None:
            if prog.wasCanceled():
                cancelled[0] = True
                return
            prog.setValue(done)
            QApplication.processEvents()

        try:
            results = compute_loo_tre_for_lambdas(src, dst, lambdas, progress_cb=_cb)
        except Exception as exc:
            prog.close()
            QMessageBox.critical(self, "Auto-λ (CV)", f"Cross-validation failed:\n{exc}")
            return
        finally:
            prog.close()
            prog.deleteLater()

        if cancelled[0]:
            return

        rec_lam = optimal_lambda(results)
        self._show_lambda_cv_dialog(results, lambdas, rec_lam)

    def _show_lambda_cv_dialog(
        self,
        results: dict,
        lambdas: list,
        rec_lam: float,
    ) -> None:
        from PyQt6.QtWidgets import (
            QDialog, QVBoxLayout, QHBoxLayout, QTableWidget,
            QTableWidgetItem, QHeaderView, QPushButton as _QPB, QLabel as _QL,
        )
        from PyQt6.QtCore import Qt as _Qt
        from PyQt6.QtGui import QColor, QFont

        dlg = QDialog(self)
        dlg.setWindowTitle("Auto-λ Cross-Validation Results")
        dlg.setMinimumWidth(560)
        layout = QVBoxLayout(dlg)

        info = _QL(
            f"LOO TRE computed on {len(self._ref_pts)} landmarks. "
            f"Recommended λ = <b>{rec_lam}</b> (lowest mean LOO TRE). "
            "Click <i>Apply</i> to set it, or close to keep the current value."
        )
        info.setWordWrap(True)
        info.setTextFormat(_Qt.TextFormat.RichText)
        layout.addWidget(info)

        cols = ["λ", "mean (px)", "median (px)", "p90 (px)", "max (px)"]
        tbl = QTableWidget(len(lambdas), len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        tbl.verticalHeader().setVisible(False)

        highlight_bg = QColor("#d4edda")
        bold = QFont()
        bold.setBold(True)

        for row, lam in enumerate(lambdas):
            s = results[float(lam)]
            is_rec = float(lam) == float(rec_lam)
            values = [
                f"{lam:.3g}",
                f"{s['mean']:.2f}",
                f"{s['median']:.2f}",
                f"{s['p90']:.2f}",
                f"{s['max']:.2f}",
            ]
            if is_rec:
                values[0] = f"{lam:.3g}  ★"
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(_Qt.AlignmentFlag.AlignCenter)
                if is_rec:
                    item.setBackground(highlight_bg)
                    item.setFont(bold)
                tbl.setItem(row, col, item)

        layout.addWidget(tbl)

        btn_row = QHBoxLayout()
        apply_btn = _QPB(f"Apply λ = {rec_lam:.3g}")
        apply_btn.setDefault(True)
        cancel_btn = _QPB("Cancel")
        btn_row.addStretch()
        btn_row.addWidget(apply_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        apply_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._reg_spin.setValue(rec_lam)
            self._fit_current()

    # ------------------------------------------------------------------
    # Iterative LOO outlier rejection
    # ------------------------------------------------------------------

    def _on_clean_outliers(self) -> None:
        """Remove confirmed landmarks flagged as outliers by iterative LOO TRE."""
        from ...logic.warp_field import iterative_loo_rejection

        src = np.array(self._mov_pts, dtype=np.float64)
        dst = np.array(self._ref_pts, dtype=np.float64)
        n = len(src)
        if n < 4:
            QMessageBox.information(
                self, "Clean Outliers",
                "Need at least 4 confirmed landmarks to run outlier rejection."
            )
            return

        reg = self._reg_spin.value()

        prog = QProgressDialog(
            "Running iterative LOO outlier rejection…", None, 0, 0, self
        )
        prog.setWindowTitle("Clean Outliers")
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.show()
        QApplication.processEvents()

        try:
            result = iterative_loo_rejection(
                src, dst,
                regularization=reg,
                outlier_factor=2.0,
                min_landmarks=4,
                max_iterations=10,
            )
        except Exception as exc:
            prog.close()
            QMessageBox.critical(self, "Clean Outliers", f"Outlier rejection failed:\n{exc}")
            return
        finally:
            prog.close()
            prog.deleteLater()

        if result["n_removed"] == 0:
            QMessageBox.information(
                self, "Clean Outliers",
                "No outlier landmarks detected — all points are consistent."
            )
            return

        self._show_clean_outliers_dialog(result, n)

    def _show_clean_outliers_dialog(self, result: dict, n_original: int) -> None:
        from PyQt6.QtWidgets import (
            QDialog, QVBoxLayout, QHBoxLayout, QTableWidget,
            QTableWidgetItem, QHeaderView, QPushButton as _QPB, QLabel as _QL,
        )
        from PyQt6.QtCore import Qt as _Qt

        dlg = QDialog(self)
        dlg.setWindowTitle("Clean Outliers — Confirm Removal")
        dlg.setMinimumWidth(520)
        layout = QVBoxLayout(dlg)

        n_kept = len(result["kept_indices"])
        n_removed = result["n_removed"]
        summary = _QL(
            f"<b>{n_removed}</b> outlier landmark(s) identified out of {n_original}. "
            f"<b>{n_kept}</b> will be kept.<br>"
            "Click <i>Apply</i> to remove them and refit TPS, or <i>Cancel</i> to keep all."
        )
        summary.setWordWrap(True)
        summary.setTextFormat(_Qt.TextFormat.RichText)
        layout.addWidget(summary)

        log = result["removal_log"]
        cols = ["Iteration", "Before", "Removed", "Threshold (px)", "Median LOO (px)", "Mean LOO (px)"]
        tbl = QTableWidget(len(log), len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        tbl.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        tbl.verticalHeader().setVisible(False)

        for row, entry in enumerate(log):
            values = [
                str(entry["iteration"]),
                str(entry["n_before"]),
                str(entry["n_removed"]),
                f"{entry['threshold_px']:.2f}",
                f"{entry['median_loo_px']:.2f}",
                f"{entry['mean_loo_px']:.2f}",
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(_Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(row, col, item)

        layout.addWidget(tbl)

        btn_row = QHBoxLayout()
        apply_btn = _QPB(f"Apply (remove {n_removed})")
        apply_btn.setDefault(True)
        cancel_btn = _QPB("Cancel")
        btn_row.addStretch()
        btn_row.addWidget(apply_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        apply_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            kept = result["kept_indices"]
            self._ref_pts = [self._ref_pts[i] for i in kept]
            self._mov_pts = [self._mov_pts[i] for i in kept]
            self._refresh_table()
            self._refresh_markers()
            self._update_action_states()
            self._fit_current()

    # ------------------------------------------------------------------
    # Apply & Save
    # ------------------------------------------------------------------

    def _on_apply_save(self) -> None:
        if len(self._ref_pts) == 0:
            if not self._has_saved_alignment:
                return
            answer = QMessageBox.question(
                self,
                "Save Empty Landmark Set",
                "No landmark pairs remain. Remove the saved landmarks and TPS alignment for this pair?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self._clear_saved_alignment()
            return

        if len(self._ref_pts) < 3:
            QMessageBox.warning(
                self, "Too few landmarks",
                "At least 3 landmark pairs are required."
            )
            return

        fit_signature = self._current_fit_signature()
        wf = self._fit_current(
            show_fold_warning=self._last_fit_signature != fit_signature
        )
        if wf is None:
            return

        current_signature = self._build_current_landmark_signature()
        selected_signature = self._selected_set_signature
        selected_metrics = self._selected_set_metrics
        points_match_selected_set = bool(
            selected_signature is not None and current_signature == selected_signature
        )

        if points_match_selected_set and selected_metrics is not None:
            stats_source = "auto_selected"
            detector_name = str(selected_metrics.get("detector_name") or "manual")
            mean_ncc = selected_metrics.get("mean_ncc")
            inliers = selected_metrics.get("inliers")
            thumb_size = selected_metrics.get("thumb_size")
            set_name = selected_metrics.get("set_name")
        else:
            stats_source = "manual_recomputed"
            if selected_signature is not None:
                QMessageBox.warning(
                    self,
                    "Statistics Recalculated",
                    "Landmark points were changed after selecting an automatic set.\n"
                    "Statistics will be recalculated from the saved points.",
                )
            detector_name = "auto->manual" if selected_signature is not None else "manual"
            mean_ncc = None
            inliers = None
            thumb_size = (
                None
                if selected_metrics is None
                else selected_metrics.get("thumb_size")
            )
            set_name = None if selected_metrics is None else selected_metrics.get("set_name")

        tre_loo_mean = None if self._last_tre is None else float(self._last_tre)
        tre_loo_p90 = None
        if self._last_loo_dists:
            tre_loo_p90 = float(
                np.percentile(np.asarray(self._last_loo_dists, dtype=np.float64), 90)
            )

        try:
            self._save_landmarks_to_db(commit=False)
            self._save_warp_field_to_db(wf, commit=False)
            self._save_selected_landmark_set_metrics_to_db(
                set_name=set_name,
                points_count=len(self._ref_pts),
                tre_loo_mean=tre_loo_mean,
                tre_loo_p90=tre_loo_p90,
                mean_ncc=mean_ncc,
                inliers=inliers,
                detector_name=detector_name,
                thumb_size=thumb_size,
                stats_source=stats_source,
                commit=False,
            )
            self.pm.db.commit()
        except Exception as exc:
            self.pm.db.rollback()
            QMessageBox.critical(
                self, "DB Error", f"Failed to save landmarks:\n{exc}"
            )
            return

        self._has_saved_alignment = True
        self._update_action_states()

        n = len(self._ref_pts)
        reg = self._reg_spin.value()
        tre_text = (
            f"LOO TRE: {self._last_tre:.2f} px" if self._last_tre is not None else "TRE: not computed"
        )
        fold_text = ""
        if self._last_jacobian_stats is not None:
            fold_text = (
                f"\nFold preview:   {self._last_jacobian_stats['n_fold']} "
                f"({self._last_jacobian_stats['pct_fold']:.2f}%)"
            )
        pair_text = f"\nPair:           ref={self.ref_wsi_id}  mov={self.moving_wsi_id}"
        QMessageBox.information(
            self,
            "TPS Alignment Saved",
            f"TPS alignment saved successfully.\n\n"
            f"Landmarks:       {n} pairs\n"
            f"Regularization:  {reg:.4f}\n"
            f"{tre_text}"
            f"{fold_text}"
            f"{pair_text}",
        )
        self.tps_applied.emit(self.moving_wsi_id, self.ref_wsi_id, wf)
        self.accept()

    # ------------------------------------------------------------------
    # Table + marker refresh
    # ------------------------------------------------------------------

    def _refresh_table(self) -> None:
        rows = self._table_rows()
        self._table.setRowCount(len(rows))
        confirmed_row_numbers = []

        for row_number, (row_kind, row_index) in enumerate(rows):
            if row_kind == "confirmed":
                rx, ry = self._ref_pts[row_index]
                mx, my = self._mov_pts[row_index]
                confirmed_row_numbers.append(row_number)
                values = [
                    QTableWidgetItem("Confirmed"),
                    QTableWidgetItem(f"{rx:.1f}"),
                    QTableWidgetItem(f"{ry:.1f}"),
                    QTableWidgetItem(f"{mx:.1f}"),
                    QTableWidgetItem(f"{my:.1f}"),
                    QTableWidgetItem("—"),
                    QTableWidgetItem("Manual"),
                    QTableWidgetItem("—"),
                ]
            else:
                pair = self._suggested_pairs[row_index]
                rx, ry = pair.ref_xy_fullres
                mx, my = pair.mov_xy_fullres
                ncc_text = f"{pair.ncc_score:.2f}"
                if pair.ncc_score < self._suggest_ncc_min_score:
                    ncc_text += " low"
                elif pair.ncc_refined:
                    ncc_text += " refined"
                values = [
                    QTableWidgetItem("Suggested"),
                    QTableWidgetItem(f"{rx:.1f}"),
                    QTableWidgetItem(f"{ry:.1f}"),
                    QTableWidgetItem(f"{mx:.1f}"),
                    QTableWidgetItem(f"{my:.1f}"),
                    QTableWidgetItem("—"),
                    QTableWidgetItem(f"{pair.detector_name} d={pair.match_distance:.1f}"),
                    QTableWidgetItem(ncc_text),
                ]
                values[0].setBackground(QColor(210, 230, 255))
                values[6].setBackground(QColor(240, 248, 255))
                values[7].setBackground(QColor(240, 248, 255))
                values[7].setToolTip(
                    "Suggested landmarks do not participate in TPS until accepted.\n"
                    "NCC is a local patch confirmation score after descriptor matching."
                )

            for col, item in enumerate(values):
                self._table.setItem(row_number, col, item)

        if self._last_loo_dists and len(self._last_loo_dists) == len(self._ref_pts):
            review_threshold, median_loo = self._loo_review_threshold(self._last_loo_dists)
            # Adaptive colour thresholds relative to the median LOO TRE:
            #   green  — < 1.5 × median  (good)
            #   yellow — 1.5 – 2.0 × median  (borderline, keep an eye on)
            #   red    — > 2.0 × median  (review / replace)
            warn_threshold = max(6.0, 1.5 * median_loo)
            for row_number, d in zip(confirmed_row_numbers, self._last_loo_dists):
                needs_review, label, tooltip = self._loo_item_details(
                    float(d),
                    review_threshold=review_threshold,
                    median_loo=median_loo,
                )
                item = QTableWidgetItem(label)
                if d <= warn_threshold:
                    item.setBackground(QColor(180, 230, 180))   # green — good
                elif d <= review_threshold:
                    item.setBackground(QColor(255, 220, 80))    # yellow — borderline
                else:
                    item.setBackground(QColor(255, 120, 100))   # red — review
                if needs_review:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                item.setToolTip(tooltip)
                self._table.setItem(row_number, 5, item)

    @staticmethod
    def _loo_review_threshold(loo_dists: List[float]) -> Tuple[float, float]:
        loo_arr = np.asarray(loo_dists, dtype=np.float64)
        median_loo = float(np.median(loo_arr))
        # Flag points whose LOO TRE exceeds 2× the median or 8 px (whichever
        # is larger).  The old 100 px floor was far too permissive and silenced
        # landmarks with 10–20 px errors that are clearly problematic.
        return max(8.0, 2.0 * median_loo), median_loo

    @staticmethod
    def _loo_item_details(
        distance_px: float,
        *,
        review_threshold: float,
        median_loo: float,
    ) -> Tuple[bool, str, str]:
        needs_review = float(distance_px) > float(review_threshold)
        ratio = distance_px / median_loo if median_loo > 0 else 0.0
        if needs_review:
            return (
                True,
                f"{distance_px:.2f} ⚠",
                f"Review this landmark: LOO TRE {distance_px:.2f} px "
                f"({ratio:.1f}× median).\n"
                f"Review threshold: {review_threshold:.2f} px "
                f"= max(8 px, 2 × median).\n"
                f"Median LOO TRE: {median_loo:.2f} px.",
            )
        return (
            False,
            f"{distance_px:.2f}",
            f"LOO TRE: {distance_px:.2f} px ({ratio:.1f}× median).\n"
            f"Review threshold: {review_threshold:.2f} px "
            f"(median LOO TRE: {median_loo:.2f} px).",
        )

    def _refresh_markers(self) -> None:
        self._ref_view.clear_markers()
        self._mov_view.clear_markers()
        ref_color = QColor(80, 200, 120)
        mov_color = QColor(255, 140, 0)
        suggested_ref_color = QColor(70, 130, 220)
        suggested_mov_color = QColor(180, 80, 200)
        selected_rows = set(self._selected_row_descriptors())
        has_selection = bool(selected_rows)
        for i, (rp, mp) in enumerate(zip(self._ref_pts, self._mov_pts)):
            is_selected = ("confirmed", i) in selected_rows
            is_dimmed = has_selection and not is_selected
            self._ref_view.add_marker(
                rp[0] / self._ref_view._scale_x,
                rp[1] / self._ref_view._scale_y,
                i,
                ref_color,
                label=str(i + 1),
                selected=is_selected,
                dimmed=is_dimmed,
            )
            self._mov_view.add_marker(
                mp[0] / self._mov_view._scale_x,
                mp[1] / self._mov_view._scale_y,
                i,
                mov_color,
                label=str(i + 1),
                selected=is_selected,
                dimmed=is_dimmed,
            )

        for i, pair in enumerate(self._suggested_pairs):
            is_selected = ("suggested", i) in selected_rows
            is_dimmed = has_selection and not is_selected
            self._ref_view.add_marker(
                pair.ref_xy_fullres[0] / self._ref_view._scale_x,
                pair.ref_xy_fullres[1] / self._ref_view._scale_y,
                i,
                suggested_ref_color,
                pen_style=Qt.PenStyle.DashLine,
                radius=10.0,
                fill_alpha=45,
                selected=is_selected,
                dimmed=is_dimmed,
            )
            self._mov_view.add_marker(
                pair.mov_xy_fullres[0] / self._mov_view._scale_x,
                pair.mov_xy_fullres[1] / self._mov_view._scale_y,
                i,
                suggested_mov_color,
                pen_style=Qt.PenStyle.DashLine,
                radius=10.0,
                fill_alpha=45,
                selected=is_selected,
                dimmed=is_dimmed,
            )




