"""QGraphics item representing a positive cell detection."""

from __future__ import annotations

from typing import Optional

import json
import math
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QBrush, QPen, QPolygonF
from PyQt6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsPolygonItem


class DetectionItem(QGraphicsEllipseItem):
    """Small circle marking a positive cell detection (centroid)."""

    def __init__(self, detection: dict, parent: Optional[QGraphicsItem] = None):
        # detection dict structure produced by qupath_parser
        x = detection["x"]
        y = detection["y"]
        # Determine nucleus radius (fallback to 4)
        radius_val: float = detection.get("radius") or (
            math.sqrt(detection.get("area", 0) / math.pi) if detection.get("area") else 4.0
        )
        nucleus_r = max(radius_val, 2.0)
        super().__init__(x - nucleus_r, y - nucleus_r, nucleus_r * 2, nucleus_r * 2, parent)

        is_pos = detection.get("is_positive", False)
        color = QColor(255, 0, 0) if is_pos else QColor(0, 0, 255)
        pen = QPen(color, 1)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 120)))
        self.setZValue(10.0)

        # Draw boundary polygon if present / generated
        boundary_geojson = detection.get("boundary_geojson")
        poly_item: QGraphicsPolygonItem | None = None
        coords = None
        if boundary_geojson:
            try:
                data = json.loads(boundary_geojson)
                if data.get("type") == "Polygon" and data.get("coordinates"):
                    coords = data["coordinates"][0]  # first ring
            except Exception:
                coords = None
        # generate circle if coords not present
        if coords is None:
            # 16-gon circle approximation
            sides = 16
            coords = [
                [
                    x + radius_val * math.cos(2 * math.pi * i / sides),
                    y + radius_val * math.sin(2 * math.pi * i / sides),
                ]
                for i in range(sides)
            ]
        poly = QPolygonF()
        for px, py in coords:
            poly.append(QPointF(px, py))
        poly_item = QGraphicsPolygonItem(poly, parent)
        poly_pen = QPen(color, 1)
        poly_pen.setCosmetic(True)
        poly_item.setPen(poly_pen)
        poly_item.setBrush(QBrush(QColor(0, 0, 0, 0)))  # transparent fill
        poly_item.setZValue(9.9)

        # store class for filtering
        self._class_name: str | None = detection.get("class")

    @property
    def class_name(self) -> str | None:
        return self._class_name
