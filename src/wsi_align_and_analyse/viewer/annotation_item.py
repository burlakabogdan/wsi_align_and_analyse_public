from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter, QPen, QPainterPath
from PyQt6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QStyleOptionGraphicsItem,
    QWidget,
)
import json
from shapely import wkt
from shapely.geometry import Point, Polygon, shape as _shape

# from ..db.models import Annotation
# from ..logging import get_logger
import logging

log = logging.getLogger(__name__)   


class AnnotationItem(QGraphicsItem):
    """QGraphicsItem for a single annotation.

    Accepts either an ORM `Annotation` instance **or** a raw GeoJSON string.  The
    item always initialises `geometry`, `pen`, and `brush` so that Qt paint/
    layout methods never raise `AttributeError` even if the input is invalid.
    """

    def __init__(self, annotation: Optional[Annotation | str], parent: Optional[QGraphicsItem] = None):
        super().__init__(parent)

        # ------------------------------------------------------------------
        # Default state to guarantee attributes exist
        # ------------------------------------------------------------------
        self.geometry = None  # type: Optional[Polygon | Point]
        self.pen = QPen(QColor(255, 255, 0, 150), 1)  # cosmetic pen
        self.pen.setCosmetic(True)
        self.brush = QBrush(QColor(255, 255, 0, 40))

        # ------------------------------------------------------------------
        # Extract GeoJSON string & meta depending on input type
        # ------------------------------------------------------------------
        if isinstance(annotation, str):
            geojson_str = annotation
            ann_id = "<str>"
            class_name = "GeoJSON"
        else:
            self.annotation = annotation  # keep reference for caller if needed
            geojson_str = annotation.geojson
            ann_id = annotation.id
            class_name = getattr(annotation, "classification", "")

        # ------------------------------------------------------------------
        # Parse geometry
        # ------------------------------------------------------------------
        try:
            self.geometry = self._geometry_from_geojson(geojson_str)
        except Exception as e:
            log.error("Annotation %s: failed to parse GeoJSON (%s)", ann_id, e)

        log.info(
            "Creating AnnotationItem: id=%s, type=%s, class='%s'",
            ann_id,
            self.geometry.geom_type if self.geometry else "None",
            class_name,
        )

        # Visual style can depend on class_name later; for now default
        self.set_style()

    def _geometry_from_geojson(self, geojson_str: str):
        """Return shapely geometry from a GeoJSON string. None on failure."""
        try:
            gj = json.loads(geojson_str)
            geom_obj = gj.get("geometry") if isinstance(gj, dict) and "geometry" in gj else gj
            return _shape(geom_obj)
        except Exception as err:
            log.error("Cannot parse geometry from GeoJSON: %s", err)
            return None

    def set_style(self):
        """Set the visual style of the annotation based on its properties."""
        # Example: color based on classification name
        if getattr(self, "annotation", None) and self.annotation.classification == "Positive":
            color = QColor(255, 0, 0, 150)  # Red for positive
        elif getattr(self, "annotation", None) and self.annotation.classification == "Negative":
            color = QColor(0, 255, 0, 150)  # Green for negative
        else:
            color = QColor(255, 255, 0, 150)  # Yellow for other

        self.pen = QPen(color, 2)  # Pen for outline
        self.pen.setCosmetic(True)  # Pen width is constant regardless of zoom
        self.brush = QBrush(QColor(color.red(), color.green(), color.blue(), 50))  # Semi-transparent fill

    def boundingRect(self) -> QRectF:
        """Return the bounding box of the annotation."""
        if not self.geometry:
            return QRectF()
        minx, miny, maxx, maxy = self.geometry.bounds
        return QRectF(QPointF(minx, miny), QPointF(maxx, maxy))

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: Optional[QWidget] = None) -> None:
        """Paint the annotation."""
        if not self.geometry:
            return  # nothing to draw
        painter.setPen(self.pen)
        painter.setBrush(self.brush)

        if isinstance(self.geometry, Polygon):
            # Use QPainterPath to properly support polygons with holes (interior rings)
            path = QPainterPath()
            
            # Add exterior ring
            exterior_coords = list(self.geometry.exterior.coords)
            if exterior_coords:
                path.moveTo(QPointF(exterior_coords[0][0], exterior_coords[0][1]))
                for x, y in exterior_coords[1:]:
                    path.lineTo(QPointF(x, y))
                path.closeSubpath()
            
            # Add interior rings (holes)
            for interior in self.geometry.interiors:
                interior_coords = list(interior.coords)
                if interior_coords:
                    path.moveTo(QPointF(interior_coords[0][0], interior_coords[0][1]))
                    for x, y in interior_coords[1:]:
                        path.lineTo(QPointF(x, y))
                    path.closeSubpath()
            
            # Set fill rule to properly handle holes
            # OddEvenFill: alternates filled/unfilled for overlapping paths (correct for GeoJSON holes)
            path.setFillRule(Qt.FillRule.OddEvenFill)
            
            # Draw the complete path with holes
            painter.drawPath(path)
        elif isinstance(self.geometry, Point):
            # Draw a small circle or square for points
            painter.drawEllipse(QPointF(self.geometry.x, self.geometry.y), 2, 2)


class GeoJSONAnnotationItem:
    """A class for parsing and rendering GeoJSON annotations."""

    def __init__(self, geojson_str: str, parent=None):
        self.annotation_item = AnnotationItem(geojson_str, parent)

    class AnnotationItem(QGraphicsPathItem):
        """A QGraphicsItem for displaying a single GeoJSON annotation."""

        def __init__(self, geojson_str: str, parent=None):
            super().__init__(parent)
            self.setPen(QPen(QColor("yellow"), 2))  # Default pen
            self.setBrush(QBrush(QColor(255, 255, 0, 50)))  # Semi-transparent yellow

            try:
                geojson = json.loads(geojson_str)
                path = self._create_path_from_geojson(geojson)
                self.setPath(path)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                log.error(f"Failed to parse GeoJSON for annotation: {e}")

        def _create_path_from_geojson(self, geojson: dict) -> QPainterPath:
            """Creates a QPainterPath from a GeoJSON geometry object."""
            path = QPainterPath()
            geom_type = geojson.get("type")
            coordinates = geojson.get("coordinates")

            if geom_type == "Polygon":
                for ring in coordinates:
                    start_point = QPointF(ring[0][0], ring[0][1])
                    path.moveTo(start_point)
                    for point in ring[1:]:
                        path.lineTo(QPointF(point[0], point[1]))
                    path.closeSubpath()
            elif geom_type == "MultiPolygon":
                for polygon in coordinates:
                    for ring in polygon:
                        start_point = QPointF(ring[0][0], ring[0][1])
                        path.moveTo(start_point)
                        for point in ring[1:]:
                            path.lineTo(QPointF(point[0], point[1]))
                        path.closeSubpath()
            else:
                log.warning(f"Unsupported GeoJSON geometry type: {geom_type}")

            return path
