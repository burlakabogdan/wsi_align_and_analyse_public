"""QGraphics item displaying a GeoJSON Feature polygon (annotation or cell)."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Optional

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QBrush, QPen, QPainterPath, QPainterPathStroker
from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsItem, QStyleOptionGraphicsItem, QWidget
import time
import random
import logging

log = logging.getLogger(__name__)


class FeatureItem(QGraphicsPathItem):
    """Polygon representing a full GeoJSON feature with support for holes.

    Parameters
    ----------
    coords : list[tuple[float,float]]
        Ordered coordinates of outer ring (for backward compatibility).
    rings : list[list[tuple[float,float]]] | None
        All polygon rings: [0]=exterior, [1+]=interior holes.
        If provided, this takes precedence over `coords`.
    class_name : str | None
        For future filtering / colouring.
    color : tuple[int,int,int] | None
        RGB triple from classification_color; if *None* fallback to grey.
    parent : QGraphicsItem | None
        Scene parent.
    """

    def __init__(
        self,
        coords: List[Tuple[float, float]],
        rings: Optional[List[List[Tuple[float, float]]]] = None,
        class_name: Optional[str] = None,
        color: Optional[Tuple[int, int, int]] = None,
        parent: Optional[QGraphicsItem] = None,
    ) -> None:
        super().__init__(parent)

        # Use rings if provided and non-empty, otherwise fall back to coords
        # This ensures backward compatibility and handles empty rings lists
        polygon_rings = rings if (rings is not None and len(rings) > 0) else [coords]

        # Build QPainterPath with all rings (exterior + interior holes)
        path = QPainterPath()
        
        for ring_coords in polygon_rings:
            if not ring_coords:
                continue
            # Start the subpath
            path.moveTo(QPointF(ring_coords[0][0], ring_coords[0][1]))
            for x, y in ring_coords[1:]:
                path.lineTo(QPointF(x, y))
            path.closeSubpath()
        
        # Set fill rule to properly handle holes
        # OddEvenFill alternates filled/unfilled for overlapping paths
        path.setFillRule(Qt.FillRule.OddEvenFill)
        
        self.setPath(path)

        rgb = QColor(*color) if color else QColor(128, 128, 128)
        pen = QPen(rgb, 1)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setBrush(QBrush(QColor(rgb.red(), rgb.green(), rgb.blue(), 40)))
        self.setZValue(9.8)  # below DetectionItem but above slide pixels
        self._class_name = class_name
        
        # Store original pen for restoring after highlight
        self._original_pen = pen
        self._highlight_pen = QPen(QColor(255, 255, 0), 3)  # Bright yellow, thicker
        self._highlight_pen.setCosmetic(True)

    @property
    def class_name(self) -> str | None:
        return self._class_name

    def set_highlight(self, enabled: bool) -> None:
        """Enable or disable visual highlight for this item."""
        if enabled:
            self.setPen(self._highlight_pen)
            # Optional: bring to front?
            self.setZValue(9.9) 
        else:
            self.setPen(self._original_pen)
            self.setZValue(9.8)

    def paint(self, painter, option, widget):
        """Override paint to profile rendering performance (sampled)."""
        # Sample 1 in 10000 draws to avoid spam
        should_profile = (random.random() < 0.0001)
        
        t0 = 0
        if should_profile:
            t0 = time.perf_counter()
            
        super().paint(painter, option, widget)
        
        if should_profile:
            dt = (time.perf_counter() - t0) * 1000 # ms
            log.info(f"⏱️  FeatureItem.paint took {dt:.3f} ms")


class ClassFeatureGroup(QGraphicsPathItem):
    """Groups all features of a single class into one QGraphicsPathItem.
    
    This dramatically improves performance by reducing the number of scene items
    from hundreds of thousands to just a few dozen (one per class).
    
    Parameters
    ----------
    class_name : str
        Name of the feature class
    color : tuple[int,int,int] | None
        RGB color for this class
    parent : QGraphicsItem | None
        Scene parent
    """
    
    def __init__(
        self,
        class_name: str,
        color: Optional[Tuple[int, int, int]] = None,
        parent: Optional[QGraphicsItem] = None,
    ) -> None:
        super().__init__(parent)
        
        self._class_name = class_name
        self._feature_count = 0
        self._path = QPainterPath()
        self._path.setFillRule(Qt.FillRule.OddEvenFill)
        self._path_applied = False  # True once setPath() has been called
        self._feature_entries: List[Dict[str, Any]] = []
        self._feature_lookup: Dict[int, Dict[str, Any]] = {}
        
        # Hide immediately so finalize() defers setPath() until setVisible(True)
        super().setVisible(False)
        
        # Set up appearance
        rgb = QColor(*color) if color else QColor(128, 128, 128)
        pen = QPen(rgb, 1)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setBrush(QBrush(QColor(rgb.red(), rgb.green(), rgb.blue(), 40)))
        self.setZValue(9.8)
        
        self._original_pen = pen
        self._highlight_pen = QPen(QColor(255, 255, 0), 3)
        self._highlight_pen.setCosmetic(True)
    
    @property
    def class_name(self) -> str:
        return self._class_name
    
    @property
    def feature_count(self) -> int:
        return self._feature_count
    
    @staticmethod
    def _build_path_from_rings(rings: List[List[Tuple[float, float]]]) -> QPainterPath:
        path = QPainterPath()
        for ring_coords in rings:
            if not ring_coords:
                continue
            path.moveTo(QPointF(ring_coords[0][0], ring_coords[0][1]))
            for x, y in ring_coords[1:]:
                path.lineTo(QPointF(x, y))
            path.closeSubpath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        return path

    @staticmethod
    def _rings_bbox(rings: List[List[Tuple[float, float]]]) -> tuple[float, float, float, float] | None:
        xs: List[float] = []
        ys: List[float] = []
        for ring in rings:
            for x, y in ring:
                xs.append(float(x))
                ys.append(float(y))
        if not xs or not ys:
            return None
        return (min(xs), min(ys), max(xs), max(ys))

    def add_feature(
        self,
        coords: List[Tuple[float, float]],
        rings: Optional[List[List[Tuple[float, float]]]] = None,
        *,
        feature_id: Optional[int] = None,
    ) -> None:
        """Add a feature's geometry to this group.
        
        Parameters
        ----------
        coords : list[tuple[float,float]]
            Outer ring coordinates (for backward compatibility)
        rings : list[list[tuple[float,float]]] | None
            All polygon rings: [0]=exterior, [1+]=interior holes
        feature_id : int | None
            Feature DB ID for per-feature hit-testing.
        """
        polygon_rings = rings if (rings is not None and len(rings) > 0) else [coords]
        
        for ring_coords in polygon_rings:
            if not ring_coords:
                continue
            self._path.moveTo(QPointF(ring_coords[0][0], ring_coords[0][1]))
            for x, y in ring_coords[1:]:
                self._path.lineTo(QPointF(x, y))
            self._path.closeSubpath()

        if feature_id is not None:
            bbox = self._rings_bbox(polygon_rings)
            if bbox is not None:
                entry = {
                    "feature_id": int(feature_id),
                    "bbox": bbox,
                    "rings": polygon_rings,
                    "path": None,
                }
                self._feature_entries.append(entry)
                self._feature_lookup[int(feature_id)] = entry
        
        self._feature_count += 1

    def find_feature_at_scene_pos(
        self,
        scene_pos: QPointF,
        *,
        tolerance: float = 0.0,
    ) -> Optional[int]:
        """Return feature_id for the feature containing *scene_pos* or None.

        Parameters
        ----------
        scene_pos : QPointF
            Scene-space click position.
        tolerance : float
            Extra hit radius in *local scene units* (0 disables tolerance).
        """
        if not self._feature_entries:
            return None

        local_pos = self.mapFromScene(scene_pos)
        x = float(local_pos.x())
        y = float(local_pos.y())
        tol = max(0.0, float(tolerance))

        for entry in reversed(self._feature_entries):
            min_x, min_y, max_x, max_y = entry["bbox"]
            if x < (min_x - tol) or x > (max_x + tol) or y < (min_y - tol) or y > (max_y + tol):
                continue

            feature_path = entry.get("path")
            if feature_path is None:
                feature_path = self._build_path_from_rings(entry["rings"])
                entry["path"] = feature_path

            if feature_path.contains(local_pos):
                return int(entry["feature_id"])

            if tol <= 0.0:
                continue

            hit_width = entry.get("hit_width")
            hit_path = entry.get("hit_path")
            if hit_path is None or hit_width != tol:
                stroker = QPainterPathStroker()
                stroker.setWidth(max(tol * 2.0, 1e-6))
                stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
                stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                hit_path = stroker.createStroke(feature_path)
                entry["hit_path"] = hit_path
                entry["hit_width"] = tol

            if hit_path.contains(local_pos):
                return int(entry["feature_id"])

        return None

    def get_feature_path(self, feature_id: int) -> Optional[QPainterPath]:
        """Return local-space feature path for *feature_id*."""
        entry = self._feature_lookup.get(int(feature_id))
        if entry is None:
            return None

        feature_path = entry.get("path")
        if feature_path is None:
            feature_path = self._build_path_from_rings(entry["rings"])
            entry["path"] = feature_path

        return QPainterPath(feature_path)
    
    def finalize(self) -> None:
        """Call after adding all features.
        
        setPath() is deferred until the item becomes visible to avoid
        the expensive Qt geometry recalculation for hidden items.
        If the item is already visible, applies the path immediately.
        """
        if self.isVisible():
            self._path_applied = True
            super().setPath(self._path)

    def setVisible(self, visible: bool) -> None:  # type: ignore[override]
        """Apply deferred path on first show."""
        if visible and not self._path_applied:
            self._path_applied = True
            super().setPath(self._path)
        super().setVisible(visible)

    def set_highlight(self, enabled: bool) -> None:
        """Enable or disable visual highlight for this group."""
        if enabled:
            self.setPen(self._highlight_pen)
            self.setZValue(9.9)
        else:
            self.setPen(self._original_pen)
            self.setZValue(9.8)
