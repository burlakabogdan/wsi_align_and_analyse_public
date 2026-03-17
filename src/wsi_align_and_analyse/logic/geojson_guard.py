from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from typing import Any, Literal


LossMode = Literal["strict", "soft"]


@dataclass
class GeometrySanitizeResult:
    geometry: dict[str, Any] | None
    repaired: bool = False
    reason: str | None = None


@dataclass
class CellAudit:
    stage: str
    mode: LossMode = "strict"
    seen: int = 0
    written: int = 0
    skipped_by_class: int = 0
    skipped_overlap: int = 0
    skipped_invalid_geometry: int = 0
    skipped_missing_geometry: int = 0
    repaired_geometry: int = 0

    @property
    def total_skipped(self) -> int:
        return (
            self.skipped_by_class
            + self.skipped_overlap
            + self.skipped_invalid_geometry
            + self.skipped_missing_geometry
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "mode": self.mode,
            "seen": self.seen,
            "written": self.written,
            "skipped_by_class": self.skipped_by_class,
            "skipped_overlap": self.skipped_overlap,
            "skipped_invalid_geometry": self.skipped_invalid_geometry,
            "skipped_missing_geometry": self.skipped_missing_geometry,
            "repaired_geometry": self.repaired_geometry,
            "total_skipped": self.total_skipped,
        }

    def assert_loss_policy(self) -> None:
        if self.mode != "strict":
            return
        if self.total_skipped > 0:
            raise ValueError(
                f"{self.stage}: strict mode forbids cell loss "
                f"(seen={self.seen}, written={self.written}, "
                f"skipped={self.total_skipped}, reasons="
                f"class={self.skipped_by_class}, overlap={self.skipped_overlap}, "
                f"invalid={self.skipped_invalid_geometry}, missing={self.skipped_missing_geometry})"
            )


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, Decimal)) and not isinstance(v, bool)


def _to_xy(point: Any) -> list[float] | None:
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return None
    if not (_is_number(point[0]) and _is_number(point[1])):
        return None
    return [float(point[0]), float(point[1])]


def _close_ring(ring: Any) -> tuple[list[list[float]], bool]:
    if not isinstance(ring, (list, tuple)):
        return [], False

    cleaned: list[list[float]] = []
    for pt in ring:
        xy = _to_xy(pt)
        if xy is not None:
            cleaned.append(xy)

    if len(cleaned) < 3:
        return [], False

    repaired = False
    if cleaned[0] != cleaned[-1]:
        cleaned.append(cleaned[0].copy())
        repaired = True

    if len(cleaned) < 4:
        return [], repaired
    return cleaned, repaired


def _sanitize_polygon_coordinates(coords: Any) -> tuple[list[list[list[float]]], bool]:
    if not isinstance(coords, (list, tuple)) or not coords:
        return [], False

    if isinstance(coords[0], (list, tuple)) and coords[0] and _is_number(coords[0][0]):
        rings_raw = [coords]
    else:
        rings_raw = coords

    rings: list[list[list[float]]] = []
    repaired = False
    for ring in rings_raw:
        closed, ring_repaired = _close_ring(ring)
        repaired = repaired or ring_repaired
        if closed:
            rings.append(closed)
    return rings, repaired


def _sanitize_multipolygon_coordinates(coords: Any) -> tuple[list[list[list[list[float]]]], bool]:
    if not isinstance(coords, (list, tuple)):
        return [], False
    polys: list[list[list[list[float]]]] = []
    repaired = False
    for poly in coords:
        rings, poly_repaired = _sanitize_polygon_coordinates(poly)
        repaired = repaired or poly_repaired
        if rings:
            polys.append(rings)
    return polys, repaired


def _sanitize_linestring(coords: Any) -> list[list[float]]:
    if not isinstance(coords, (list, tuple)):
        return []
    pts = [xy for xy in (_to_xy(pt) for pt in coords) if xy is not None]
    return pts if len(pts) >= 2 else []


def _to_obj(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="ignore")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        return json.loads(value)
    return None


def sanitize_geojson_geometry(value: Any) -> GeometrySanitizeResult:
    """Return valid geometry dict, repairing simple ring issues when possible."""
    try:
        obj = _to_obj(value)
    except Exception:
        return GeometrySanitizeResult(None, repaired=False, reason="json-decode-error")

    if obj is None:
        return GeometrySanitizeResult(None, repaired=False, reason="empty")

    if not isinstance(obj, dict):
        return GeometrySanitizeResult(None, repaired=False, reason="not-a-dict")

    g_type = obj.get("type")

    if g_type == "Feature":
        return sanitize_geojson_geometry(obj.get("geometry"))

    if g_type == "FeatureCollection":
        repaired_any = False
        for feat in obj.get("features", []) or []:
            if not isinstance(feat, dict):
                continue
            sub = sanitize_geojson_geometry(feat.get("geometry"))
            repaired_any = repaired_any or sub.repaired
            if sub.geometry is not None:
                return GeometrySanitizeResult(sub.geometry, repaired=repaired_any, reason=None)
        return GeometrySanitizeResult(None, repaired=repaired_any, reason="empty-feature-collection")

    if g_type == "Polygon":
        rings, repaired = _sanitize_polygon_coordinates(obj.get("coordinates"))
        if not rings:
            return GeometrySanitizeResult(None, repaired=repaired, reason="invalid-polygon")
        return GeometrySanitizeResult({"type": "Polygon", "coordinates": rings}, repaired=repaired)

    if g_type == "MultiPolygon":
        polys, repaired = _sanitize_multipolygon_coordinates(obj.get("coordinates"))
        if not polys:
            return GeometrySanitizeResult(None, repaired=repaired, reason="invalid-multipolygon")
        return GeometrySanitizeResult({"type": "MultiPolygon", "coordinates": polys}, repaired=repaired)

    if g_type == "Point":
        xy = _to_xy(obj.get("coordinates"))
        if xy is None:
            return GeometrySanitizeResult(None, repaired=False, reason="invalid-point")
        return GeometrySanitizeResult({"type": "Point", "coordinates": xy}, repaired=False)

    if g_type == "LineString":
        pts = _sanitize_linestring(obj.get("coordinates"))
        if not pts:
            return GeometrySanitizeResult(None, repaired=False, reason="invalid-linestring")
        return GeometrySanitizeResult({"type": "LineString", "coordinates": pts}, repaired=False)

    if g_type == "MultiLineString":
        raw = obj.get("coordinates")
        if not isinstance(raw, (list, tuple)):
            return GeometrySanitizeResult(None, repaired=False, reason="invalid-multilinestring")
        lines = []
        for line in raw:
            pts = _sanitize_linestring(line)
            if pts:
                lines.append(pts)
        if not lines:
            return GeometrySanitizeResult(None, repaired=False, reason="invalid-multilinestring")
        return GeometrySanitizeResult({"type": "MultiLineString", "coordinates": lines}, repaired=False)

    if g_type == "MultiPoint":
        raw = obj.get("coordinates")
        if not isinstance(raw, (list, tuple)):
            return GeometrySanitizeResult(None, repaired=False, reason="invalid-multipoint")
        pts = [xy for xy in (_to_xy(pt) for pt in raw) if xy is not None]
        if not pts:
            return GeometrySanitizeResult(None, repaired=False, reason="invalid-multipoint")
        return GeometrySanitizeResult({"type": "MultiPoint", "coordinates": pts}, repaired=False)

    return GeometrySanitizeResult(None, repaired=False, reason=f"unsupported-type:{g_type}")
