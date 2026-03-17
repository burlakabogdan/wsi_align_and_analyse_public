"""Feature data-access helpers.

Extracted from ProjectManager to keep that class focused on project-level
orchestration.  All methods here operate on a single SQLAlchemy Session
that is injected at construction time.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Iterable, Optional, Tuple

import msgpack
from sqlalchemy import bindparam, delete, func, or_, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..db.models import Feature, FeatureMeasurement, FeaturePoint, WsiFile

log = logging.getLogger(__name__)


class FeatureRepository:
    """Data-access helpers for Feature rows and their coordinate points."""

    def __init__(self, session: Session, feature_cache_manager=None) -> None:
        self._db = session
        self.feature_cache_manager = feature_cache_manager
        self._wsi_pixel_size_cache: dict[int, tuple[float | None, float | None]] = {}

    def _get_wsi_pixel_size_um(
        self,
        wsi_id: int,
        wsi_path: str | None,
    ) -> tuple[float | None, float | None]:
        """Return slide pixel size (µm/px) for *wsi_id*.

        Metadata is read lazily and cached per WSI for repeated feature-info requests.
        """
        cache_key = int(wsi_id)
        cached = self._wsi_pixel_size_cache.get(cache_key)
        if cached is not None:
            return cached

        pixel_size_x: float | None = None
        pixel_size_y: float | None = None

        if wsi_path:
            try:
                from .wsi_metadata import resolve_slide_metadata

                meta, _source = resolve_slide_metadata(
                    session=self._db,
                    wsi_id=wsi_id,
                    wsi_path=wsi_path,
                )
                if meta is not None:
                    raw_x = getattr(meta, "pixel_size_x", None)
                    raw_y = getattr(meta, "pixel_size_y", None)
                    if raw_x is not None:
                        px = float(raw_x)
                        if px > 0:
                            pixel_size_x = px
                    if raw_y is not None:
                        py = float(raw_y)
                        if py > 0:
                            pixel_size_y = py
            except Exception:
                log.debug(
                    "Unable to read WSI pixel size metadata for wsi_id=%s path=%s",
                    wsi_id,
                    wsi_path,
                    exc_info=True,
                )

        self._wsi_pixel_size_cache[cache_key] = (pixel_size_x, pixel_size_y)
        return (pixel_size_x, pixel_size_y)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_features_with_geometry(self, wsi_id: int) -> list[Feature]:
        """Return features that have geometry (points, geometry_json or exported_geometry_json).

        .. deprecated::
            Prefer :meth:`get_features_as_dicts` for thread-safe access.
        """
        from sqlalchemy.orm import selectinload
        from sqlalchemy import or_, exists

        try:
            has_points = exists(
                select(FeaturePoint.id).where(FeaturePoint.feature_id == Feature.id)
            )
            features = (
                self._db.query(Feature)
                .filter(Feature.wsi_id == wsi_id)
                .filter(or_(
                    has_points,
                    Feature.geometry_json.isnot(None),
                    Feature.exported_geometry_json.isnot(None),
                ))
                .options(selectinload(Feature.points))
                .all()
            )
            log.info("Loaded %d features with geometry for WSI %s", len(features), wsi_id)
            return features
        except SQLAlchemyError:
            log.error("get_features_with_geometry failed for WSI %s", wsi_id, exc_info=True)
            return []

    def get_features_as_dicts(self, wsi_id: int, session=None) -> list[dict]:
        """Return features with geometry as plain dicts (thread-safe).

        Uses raw SQL to avoid ORM overhead and N+1 selectinload on large datasets.
        """
        import time as _time
        try:
            db_session = session if session is not None else self._db
            if db_session is None:
                log.debug("get_features_as_dicts: no session, returning []")
                return []

            conn = db_session.connection()
            _t0 = _time.perf_counter()

            # Step 1: load features that have either geometry JSON OR denormalized points.
            # Some transferred datasets keep only points with transformed coords.
            feat_rows = conn.execute(
                text(
                    "SELECT id, object_type, class_name, classification_color, "
                    "exported_class_name, exported_classification_color, "
                    "geometry_json, exported_geometry_json, "
                    "nucleus_json, exported_nucleus_json, "
                    "is_transferred "
                    "FROM features "
                    "WHERE wsi_id = :wsi_id "
                    "AND ("
                    "geometry_json IS NOT NULL "
                    "OR exported_geometry_json IS NOT NULL "
                    "OR EXISTS ("
                    "SELECT 1 FROM feature_points p WHERE p.feature_id = features.id"
                    ")"
                    ")"
                ),
                {"wsi_id": wsi_id},
            ).fetchall()

            log.info(
                "[FeatureRepo] Loaded %d feature rows in %.2fs",
                len(feat_rows), _time.perf_counter() - _t0,
            )

            if not feat_rows:
                return []

            # Step 2: load all points via JOIN (one query, no IN chunks)
            _t1 = _time.perf_counter()
            points_map: dict[int, list] = {}
            pts_rows = conn.execute(
                text(
                    "SELECT p.feature_id, p.seq, p.is_nucleus, p.x_orig, p.y_orig, "
                    "p.x_aligned, p.y_aligned "
                    "FROM feature_points p "
                    "JOIN features f ON f.id = p.feature_id "
                    "WHERE f.wsi_id = :wsi_id "
                    "ORDER BY p.feature_id, p.seq"
                ),
                {"wsi_id": wsi_id},
            ).fetchall()
            for row in pts_rows:
                fid = row[0]
                if fid not in points_map:
                    points_map[fid] = []
                points_map[fid].append(row)

            log.info(
                "[FeatureRepo] Loaded points for %d features in %.2fs",
                len(points_map), _time.perf_counter() - _t1,
            )

            # Step 3: build dicts directly from raw rows (no ORM as_dict)
            result = []

            def _parse_ring_xy(ring_coords) -> list[tuple[float, float]]:
                ring: list[tuple[float, float]] = []
                if not isinstance(ring_coords, (list, tuple)):
                    return ring
                for pt in ring_coords:
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        continue
                    try:
                        ring.append((float(pt[0]), float(pt[1])))
                    except Exception:
                        continue
                return ring

            def _extract_rings_from_geojson(obj) -> list[list[tuple[float, float]]]:
                if not isinstance(obj, dict):
                    return []

                g_type = obj.get("type")
                if g_type == "Feature":
                    return _extract_rings_from_geojson(obj.get("geometry") or {})

                if g_type == "FeatureCollection":
                    out: list[list[tuple[float, float]]] = []
                    for feat_obj in obj.get("features", []) or []:
                        out.extend(_extract_rings_from_geojson(feat_obj))
                    return out

                if g_type == "Polygon":
                    out = []
                    for ring_coords in obj.get("coordinates", []) or []:
                        ring = _parse_ring_xy(ring_coords)
                        if ring:
                            out.append(ring)
                    return out

                if g_type == "MultiPolygon":
                    out = []
                    for poly in obj.get("coordinates", []) or []:
                        if not isinstance(poly, (list, tuple)):
                            continue
                        for ring_coords in poly:
                            ring = _parse_ring_xy(ring_coords)
                            if ring:
                                out.append(ring)
                    return out

                if g_type == "Point":
                    xy = obj.get("coordinates", [None, None])
                    if isinstance(xy, (list, tuple)) and len(xy) >= 2 and xy[0] is not None and xy[1] is not None:
                        try:
                            return [[(float(xy[0]), float(xy[1]))]]
                        except Exception:
                            return []

                return []

            transferred_total = 0
            transferred_with_rings = 0
            for r in feat_rows:
                fid, obj_type, cls_name, cls_color, exp_cls, exp_col, \
                    geom_json, exp_geom_json, nuc_json, exp_nuc_json, is_transferred = r
                is_transferred_bool = bool(is_transferred)
                if is_transferred_bool:
                    transferred_total += 1

                coords: list = []
                rings: list = []

                pts = points_map.get(fid)
                if pts:
                    has_aligned = any(p[5] is not None for p in pts)
                    outer = [p for p in pts if not p[2]]
                    nucleus = [p for p in pts if p[2]]
                    if has_aligned:
                        coords = [(float(p[5] or p[3]), float(p[6] or p[4])) for p in outer]
                    else:
                        coords = [(float(p[3]), float(p[4])) for p in outer]
                    if coords:
                        rings.append(coords)
                    if nucleus and obj_type == 'cell':
                        if has_aligned:
                            nuc_coords = [(float(p[5] or p[3]), float(p[6] or p[4])) for p in nucleus]
                        else:
                            nuc_coords = [(float(p[3]), float(p[4])) for p in nucleus]
                        if nuc_coords:
                            rings.append(nuc_coords)
                else:
                    # JSON fallback
                    src_geom = (exp_geom_json or geom_json) if is_transferred else (geom_json or exp_geom_json)
                    if src_geom:
                        try:
                            geom = json.loads(src_geom)
                            rings = _extract_rings_from_geojson(geom)
                            if rings:
                                coords = rings[0]
                        except Exception:
                            pass
                    # nucleus JSON fallback for cells
                    if obj_type == 'cell' and rings:
                        n_json = (exp_nuc_json or nuc_json) if is_transferred else (nuc_json or exp_nuc_json)
                        if n_json:
                            try:
                                ng = json.loads(n_json)
                                n_rings = _extract_rings_from_geojson(ng)
                                if n_rings:
                                    rings.append(n_rings[0])
                            except Exception:
                                pass

                if is_transferred_bool:
                    final_cls = exp_cls or cls_name
                    final_col = exp_col or cls_color
                else:
                    final_cls = cls_name or exp_cls
                    final_col = cls_color or exp_col

                if is_transferred_bool and rings:
                    transferred_with_rings += 1

                # exp_col is stored as JSON string in raw SQL
                if isinstance(final_col, str):
                    try:
                        final_col = json.loads(final_col)
                    except Exception:
                        final_col = None

                result.append({
                    "feature_id": fid,
                    "coords": coords,
                    "rings": rings,
                    "class_name": final_cls,
                    "color_rgb": final_col,
                })

            log.info(
                "Loaded %d features as dicts for WSI %s | transferred=%d with_rings=%d",
                len(result),
                wsi_id,
                transferred_total,
                transferred_with_rings,
            )
            return result
        except Exception:
            log.error("get_features_as_dicts failed for WSI %s", wsi_id, exc_info=True)
            return []

    def get_features_by_wsi(self, wsi_id: int, *, only_nucleus: Optional[bool] = None) -> list[Feature]:
        """Return all Feature rows for *wsi_id*.

        Parameters
        ----------
        only_nucleus:
            True – nucleus only, False – outer ring only, None – both.
        """
        q = self._db.query(Feature).filter(Feature.wsi_id == wsi_id)
        if only_nucleus is True:
            q = q.filter(Feature.nucleus_json.isnot(None))
        elif only_nucleus is False:
            q = q.filter(Feature.nucleus_json.is_(None))
        return q.all()

    def get_points_for_feature(
        self,
        feature_id: int,
        *,
        use_aligned: bool = False,
        nucleus: bool = False,
    ) -> list[tuple[float, float]]:
        """Return ordered coordinates [(x, y)] for a feature polygon."""
        pts = (
            self._db.query(
                FeaturePoint.x_orig,
                FeaturePoint.y_orig,
                FeaturePoint.x_aligned,
                FeaturePoint.y_aligned,
                FeaturePoint.seq,
            )
            .filter(
                FeaturePoint.feature_id == feature_id,
                FeaturePoint.is_nucleus.is_(True if nucleus else False),
            )
            .order_by(FeaturePoint.seq)
            .all()
        )

        coords: list[tuple[float, float]] = []
        for x_o, y_o, x_a, y_a, _ in pts:
            x_val = x_a if use_aligned and x_a is not None else x_o
            y_val = y_a if use_aligned and y_a is not None else y_o
            if x_val is None or y_val is None:
                continue
            coords.append((float(x_val), float(y_val)))
        return coords

    def fetch_features_bulk(
        self,
        wsi_id: int,
        *,
        use_aligned: bool = False,
        nucleus: Optional[bool] = None,
        pack: bool = False,
    ) -> list[bytes | dict]:
        """Return all features with aggregated points in one SQL query.

        Uses SQLite's json_group_array to avoid N+1 per-feature lookups.

        Parameters
        ----------
        pack:
            When True each feature dict is MessagePack-encoded bytes.
        """
        fp = FeaturePoint

        x_col = fp.x_aligned if use_aligned else fp.x_orig
        y_col = fp.y_aligned if use_aligned else fp.y_orig

        coord_json = func.json_group_array(
            func.json_object("x", x_col, "y", y_col)
        ).label("coords_json")

        stmt = (
            select(
                Feature.id.label("fid"),
                Feature.object_type,
                Feature.class_name,
                Feature.classification_color,
                coord_json,
            )
            .join(fp, fp.feature_id == Feature.id)
            .where(Feature.wsi_id == wsi_id)
        )
        if nucleus is True:
            stmt = stmt.where(fp.is_nucleus.is_(True))
        elif nucleus is False:
            stmt = stmt.where(fp.is_nucleus.is_(False))

        stmt = stmt.group_by(Feature.id)

        rows = self._db.execute(stmt).all()
        result: list[bytes | dict] = []
        for r in rows:
            item = {
                "id": r.fid,
                "object_type": r.object_type,
                "class_name": r.class_name,
                "classification_color": r.classification_color,
                "coords_json": r.coords_json,
            }
            if pack:
                result.append(msgpack.packb(item, use_bin_type=True))
            else:
                result.append(item)
        return result

    def get_layers_for_wsi(self, wsi_id: int) -> Tuple[list, list]:
        """Return (annotation_layers, detection_layers) as (id, display_name) tuples."""
        feat_rows = (
            self._db.query(Feature.id, Feature.class_name)
            .filter(Feature.wsi_id == wsi_id)
            .all()
        )
        feats = [(rid, cls or f"Feature {rid}") for rid, cls in feat_rows]
        return feats, feats  # second return kept for backward compatibility

    def get_split_layers_for_wsi(self, wsi_id: int) -> Tuple[list, list]:
        """Return (annotation_layers, detection_layers) split by object_type."""
        feat_rows = (
            self._db.query(Feature.id, Feature.object_type, Feature.class_name)
            .filter(Feature.wsi_id == wsi_id)
            .all()
        )
        ann_layers, det_layers = [], []
        for rid, obj_type, cls in feat_rows:
            label = cls or f"Feature {rid}"
            if obj_type == "annotation":
                ann_layers.append((rid, label))
            elif obj_type == "cell":
                det_layers.append((rid, label))
        return ann_layers, det_layers

    def get_wsi_classes(self, wsi_id: int) -> list[dict]:
        """Return unique {name, color} dicts for a WSI, respecting transfer status."""
        try:
            stmt = text("""
                SELECT
                    COALESCE(
                        CASE WHEN is_transferred = 1 THEN exported_class_name ELSE class_name END,
                        class_name,
                        exported_class_name
                    ) as final_name,
                    COALESCE(
                        CASE WHEN is_transferred = 1 THEN exported_classification_color ELSE classification_color END,
                        classification_color,
                        exported_classification_color
                    ) as final_color
                FROM features
                WHERE wsi_id = :wsi_id
                GROUP BY final_name, final_color
            """)
            rows = self._db.execute(stmt, {"wsi_id": wsi_id}).fetchall()

            result = []
            seen_names: set[str] = set()
            for row in rows:
                name = row[0]
                color_raw = row[1]
                display_name = name if name else "Unknown"
                if display_name in seen_names:
                    continue
                seen_names.add(display_name)

                rgb = [128, 128, 128]
                if color_raw:
                    try:
                        parsed = json.loads(color_raw) if isinstance(color_raw, str) else color_raw
                        if isinstance(parsed, (list, tuple)) and len(parsed) >= 3:
                            rgb = list(parsed)[:3]
                    except Exception:
                        pass

                result.append({"name": display_name, "color": rgb})

            result.sort(key=lambda x: x["name"])
            return result
        except SQLAlchemyError:
            log.error("get_wsi_classes failed for WSI %s", wsi_id, exc_info=True)
            return []

    def get_annotation_classes_for_wsi(self, wsi_id: int) -> list[str]:
        """Return unique annotation class names for a WSI (sorted, None → '')."""
        from sqlalchemy import distinct

        try:
            stmt = select(distinct(Feature.class_name)).where(
                Feature.wsi_id == wsi_id,
                Feature.object_type == "annotation",
            )
            rows = self._db.execute(stmt).all()
            class_names = [row[0] if row[0] is not None else "" for row in rows]
            class_names.sort(key=lambda x: (x != "", x))
            return class_names
        except SQLAlchemyError:
            log.error("get_annotation_classes_for_wsi failed for WSI %s", wsi_id, exc_info=True)
            return []

    def count_features_by_class(self, wsi_id: int, class_name: str) -> int:
        """Count features matching class_name.  'Unknown' maps to NULL."""
        from sqlalchemy import or_

        try:
            is_unknown = class_name == "Unknown"
            if is_unknown:
                return self._db.query(Feature).filter(
                    Feature.wsi_id == wsi_id,
                    or_(Feature.class_name.is_(None), Feature.exported_class_name.is_(None)),
                ).count()
            else:
                return self._db.query(Feature).filter(
                    Feature.wsi_id == wsi_id,
                    or_(
                        Feature.class_name == class_name,
                        Feature.exported_class_name == class_name,
                    ),
                ).count()
        except SQLAlchemyError:
            log.error("count_features_by_class failed", exc_info=True)
            return 0

    def get_feature_info(self, feature_id: int) -> dict | None:
        """Return detailed feature info for viewer 'Show info' dialog."""
        try:
            feature = (
                self._db.query(Feature)
                .filter(Feature.id == feature_id)
                .first()
            )
            if feature is None:
                return None

            target_path = (
                self._db.query(WsiFile.path)
                .filter(WsiFile.id == feature.wsi_id)
                .scalar()
            )
            donor_path = None
            if feature.transferred_from_wsi_id is not None:
                donor_path = (
                    self._db.query(WsiFile.path)
                    .filter(WsiFile.id == feature.transferred_from_wsi_id)
                    .scalar()
                )

            image_name = Path(target_path).name if target_path else "Unknown"
            donor_name = Path(donor_path).name if donor_path else None

            if feature.is_transferred:
                final_class = feature.exported_class_name or feature.class_name
                geom_src = feature.exported_geometry_json or feature.geometry_json
            else:
                final_class = feature.class_name or feature.exported_class_name
                geom_src = feature.geometry_json or feature.exported_geometry_json

            roi_type = "Geometry"
            if geom_src:
                try:
                    geom_obj = json.loads(geom_src) if isinstance(geom_src, str) else geom_src
                    if isinstance(geom_obj, dict):
                        g_type = geom_obj.get("type")
                        if g_type == "Feature":
                            roi_type = (geom_obj.get("geometry") or {}).get("type") or "Geometry"
                        elif g_type == "FeatureCollection":
                            first = (geom_obj.get("features") or [{}])[0]
                            roi_type = (first.get("geometry") or {}).get("type") or "Geometry"
                        else:
                            roi_type = g_type or "Geometry"
                except Exception:
                    roi_type = "Geometry"

            object_name_map = {
                "annotation": "PathAnnotationObject",
                "cell": "PathDetectionObject",
            }
            object_name = object_name_map.get(feature.object_type, "PathObject")

            def _as_xy_pair(raw_point) -> tuple[float, float] | None:
                if not isinstance(raw_point, (list, tuple)) or len(raw_point) < 2:
                    return None
                try:
                    return (float(raw_point[0]), float(raw_point[1]))
                except Exception:
                    return None

            def _extract_first_ring_xy(geo_obj) -> list[tuple[float, float]]:
                if not isinstance(geo_obj, dict):
                    return []

                g_type = geo_obj.get("type")
                if g_type == "Feature":
                    return _extract_first_ring_xy(geo_obj.get("geometry") or {})

                if g_type == "FeatureCollection":
                    for feat_obj in geo_obj.get("features", []) or []:
                        ring = _extract_first_ring_xy(feat_obj)
                        if ring:
                            return ring
                    return []

                if g_type == "Polygon":
                    rings = geo_obj.get("coordinates", []) or []
                    if not rings:
                        return []
                    out: list[tuple[float, float]] = []
                    for point in rings[0]:
                        xy = _as_xy_pair(point)
                        if xy is not None:
                            out.append(xy)
                    return out

                if g_type == "MultiPolygon":
                    polygons = geo_obj.get("coordinates", []) or []
                    if not polygons or not isinstance(polygons[0], (list, tuple)):
                        return []
                    first_poly = polygons[0]
                    if not first_poly:
                        return []
                    out = []
                    for point in first_poly[0]:
                        xy = _as_xy_pair(point)
                        if xy is not None:
                            out.append(xy)
                    return out

                if g_type == "Point":
                    xy = _as_xy_pair(geo_obj.get("coordinates", []))
                    return [xy] if xy is not None else []

                return []

            def _centroid_from_ring(ring: list[tuple[float, float]]) -> tuple[float, float] | None:
                if not ring:
                    return None
                if len(ring) == 1:
                    return ring[0]

                # Polygon centroid (shoelace), with fallback to arithmetic mean
                ring_closed = list(ring)
                if ring_closed[0] != ring_closed[-1]:
                    ring_closed.append(ring_closed[0])

                cross_sum = 0.0
                cx_num = 0.0
                cy_num = 0.0
                for idx in range(len(ring_closed) - 1):
                    x0, y0 = ring_closed[idx]
                    x1, y1 = ring_closed[idx + 1]
                    cross = x0 * y1 - x1 * y0
                    cross_sum += cross
                    cx_num += (x0 + x1) * cross
                    cy_num += (y0 + y1) * cross

                if abs(cross_sum) > 1e-12:
                    return (cx_num / (3.0 * cross_sum), cy_num / (3.0 * cross_sum))

                n = float(len(ring))
                return (
                    sum(x for x, _ in ring) / n,
                    sum(y for _, y in ring) / n,
                )

            centroid_xy: tuple[float, float] | None = None

            outer_points = [p for p in (feature.points or []) if not p.is_nucleus]
            if outer_points:
                outer_points.sort(key=lambda p: p.seq)
                has_aligned = any(
                    p.x_aligned is not None and p.y_aligned is not None
                    for p in outer_points
                )
                ring_from_points: list[tuple[float, float]] = []
                for point in outer_points:
                    if has_aligned and point.x_aligned is not None and point.y_aligned is not None:
                        ring_from_points.append((float(point.x_aligned), float(point.y_aligned)))
                    else:
                        ring_from_points.append((float(point.x_orig), float(point.y_orig)))
                centroid_xy = _centroid_from_ring(ring_from_points)

            if centroid_xy is None and geom_src:
                try:
                    geom_obj_for_centroid = (
                        json.loads(geom_src) if isinstance(geom_src, str) else geom_src
                    )
                    ring = _extract_first_ring_xy(geom_obj_for_centroid)
                    centroid_xy = _centroid_from_ring(ring)
                except Exception:
                    centroid_xy = None

            pixel_size_x_um, pixel_size_y_um = self._get_wsi_pixel_size_um(
                int(feature.wsi_id),
                target_path,
            )
            centroid_x_um = (
                float(centroid_xy[0]) * pixel_size_x_um
                if centroid_xy is not None and pixel_size_x_um is not None
                else None
            )
            centroid_y_um = (
                float(centroid_xy[1]) * pixel_size_y_um
                if centroid_xy is not None and pixel_size_y_um is not None
                else None
            )

            measurement_rows = (
                self._db.query(FeatureMeasurement.name, FeatureMeasurement.value)
                .filter(FeatureMeasurement.feature_id == feature.id)
                .order_by(FeatureMeasurement.name)
                .all()
            )
            measurements = [
                {"name": name, "value": float(value)}
                for name, value in measurement_rows
            ]

            return {
                "feature_id": feature.id,
                "image": image_name,
                "image_path": target_path,
                "object_id": feature.guid_qupath or str(feature.id),
                "name": object_name,
                "class": final_class,
                "parent": "Image",
                "roi": roi_type,
                "centroid_x": (centroid_xy[0] if centroid_xy else None),
                "centroid_y": (centroid_xy[1] if centroid_xy else None),
                "centroid_x_um": centroid_x_um,
                "centroid_y_um": centroid_y_um,
                "exported_class_name": feature.exported_class_name,
                "transferred_from_wsi_filename": donor_name,
                "transferred_from_wsi_path": donor_path,
                "class_name": feature.class_name,
                "guid_qupath": feature.guid_qupath,
                "object_type": feature.object_type,
                "measurements": measurements,
            }
        except SQLAlchemyError:
            log.error("get_feature_info failed for feature_id=%s", feature_id, exc_info=True)
            return None

    def has_features_for_wsi(self, wsi_id: int) -> bool:
        """Return True if any Feature rows exist for *wsi_id*."""
        return (
            self._db.query(Feature.id).filter(Feature.wsi_id == wsi_id).limit(1).first()
            is not None
        )

    def get_transfer_source_wsi_ids(self, wsi_id: int) -> list[int]:
        """Return donor WSI ids that transferred features into *wsi_id*."""
        try:
            rows = (
                self._db.query(Feature.transferred_from_wsi_id)
                .filter(
                    Feature.wsi_id == wsi_id,
                    Feature.is_transferred.is_(True),
                    Feature.transferred_from_wsi_id.isnot(None),
                )
                .distinct()
                .all()
            )
            donors = {int(row[0]) for row in rows if row[0] is not None}
            return sorted(donors)
        except SQLAlchemyError:
            log.error("get_transfer_source_wsi_ids failed for WSI %s", wsi_id, exc_info=True)
            return []

    def has_transferred_features_for_wsi(self, wsi_id: int) -> bool:
        """Return True if WSI likely contains transferred features."""
        try:
            has_transfer_flags = (
                self._db.query(Feature.id)
                .filter(
                    Feature.wsi_id == wsi_id,
                    or_(
                        Feature.is_transferred.is_(True),
                        Feature.transferred_from_wsi_id.isnot(None),
                    ),
                )
                .limit(1)
                .first()
                is not None
            )
            if has_transfer_flags:
                return True

            has_aligned_points = (
                self._db.query(FeaturePoint.id)
                .join(Feature, FeaturePoint.feature_id == Feature.id)
                .filter(
                    Feature.wsi_id == wsi_id,
                    or_(
                        FeaturePoint.x_aligned.isnot(None),
                        FeaturePoint.y_aligned.isnot(None),
                    ),
                )
                .limit(1)
                .first()
                is not None
            )
            if has_aligned_points:
                return True

            # Legacy fallback for old transfers that may not have flags/points.
            has_exported_payload = (
                self._db.query(Feature.id)
                .filter(
                    Feature.wsi_id == wsi_id,
                    or_(
                        Feature.exported_geometry_json.isnot(None),
                        Feature.exported_nucleus_json.isnot(None),
                        Feature.exported_class_name.isnot(None),
                        Feature.exported_classification_color.isnot(None),
                    ),
                )
                .limit(1)
                .first()
                is not None
            )
            return has_exported_payload
        except SQLAlchemyError:
            log.error("has_transferred_features_for_wsi failed for WSI %s", wsi_id, exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    _DELETE_CHUNK_SIZE = 2000
    _FEATURE_DELETE_CHUNK_SIZE = 500

    @staticmethod
    def _iter_chunks(items: list[int], chunk_size: int) -> Iterable[list[int]]:
        for start in range(0, len(items), chunk_size):
            yield items[start:start + chunk_size]

    def _get_feature_ids_for_class(self, wsi_id: int, class_name: str) -> list[int]:
        is_unknown = class_name == "Unknown"

        regular_filter = (
            Feature.class_name.is_(None)
            if is_unknown
            else Feature.class_name == class_name
        )
        transferred_filter = (
            Feature.exported_class_name.is_(None)
            if is_unknown
            else Feature.exported_class_name == class_name
        )

        regular_ids = (
            self._db.query(Feature.id)
            .filter(
                Feature.wsi_id == wsi_id,
                regular_filter,
                or_(Feature.is_transferred.is_(False), Feature.is_transferred.is_(None)),
            )
            .all()
        )
        transferred_ids = (
            self._db.query(Feature.id)
            .filter(
                Feature.wsi_id == wsi_id,
                transferred_filter,
                Feature.is_transferred.is_(True),
            )
            .all()
        )

        feature_ids = {fid for (fid,) in regular_ids}
        feature_ids.update(fid for (fid,) in transferred_ids)
        return sorted(feature_ids)

    @staticmethod
    def _get_feature_ids_for_class_conn(conn: Connection, wsi_id: int, class_name: str) -> list[int]:
        if class_name == "Unknown":
            regular_stmt = text(
                "SELECT id FROM features "
                "WHERE wsi_id = :wsi_id "
                "AND class_name IS NULL "
                "AND (is_transferred = 0 OR is_transferred IS NULL)"
            )
            transferred_stmt = text(
                "SELECT id FROM features "
                "WHERE wsi_id = :wsi_id "
                "AND exported_class_name IS NULL "
                "AND is_transferred = 1"
            )
            params = {"wsi_id": wsi_id}
        else:
            regular_stmt = text(
                "SELECT id FROM features "
                "WHERE wsi_id = :wsi_id "
                "AND class_name = :class_name "
                "AND (is_transferred = 0 OR is_transferred IS NULL)"
            )
            transferred_stmt = text(
                "SELECT id FROM features "
                "WHERE wsi_id = :wsi_id "
                "AND exported_class_name = :class_name "
                "AND is_transferred = 1"
            )
            params = {"wsi_id": wsi_id, "class_name": class_name}

        feature_ids = {row[0] for row in conn.execute(regular_stmt, params)}
        feature_ids.update(row[0] for row in conn.execute(transferred_stmt, params))
        return sorted(feature_ids)

    def _delete_feature_children_by_ids(
        self,
        table_name: str,
        feature_ids: list[int],
        *,
        progress=None,
        pct_start: int,
        pct_end: int,
        label: str,
    ) -> None:
        if not feature_ids:
            return

        total_chunks = max(1, (len(feature_ids) + self._DELETE_CHUNK_SIZE - 1) // self._DELETE_CHUNK_SIZE)
        table = text(f"DELETE FROM {table_name} WHERE feature_id IN :feature_ids").bindparams(
            bindparam("feature_ids", expanding=True)
        )
        for chunk_idx, chunk in enumerate(self._iter_chunks(feature_ids, self._DELETE_CHUNK_SIZE), start=1):
            self._db.execute(table, {"feature_ids": chunk})
            log.debug(
                "Deleted %s chunk %d/%d for %d feature ids",
                table_name,
                chunk_idx,
                total_chunks,
                len(chunk),
            )
            if progress:
                pct = pct_start + int(chunk_idx / total_chunks * (pct_end - pct_start))
                progress.set_progress(pct, label)

    def _populate_temp_feature_ids(self, conn: Connection | list[int], feature_ids: list[int] | None = None) -> None:
        if feature_ids is None:
            feature_ids = conn
            conn = self._db.connection()
        conn.execute(text("DROP TABLE IF EXISTS temp_target_feature_ids"))
        conn.execute(
            text(
                "CREATE TEMP TABLE temp_target_feature_ids ("
                "feature_id INTEGER PRIMARY KEY"
                ") WITHOUT ROWID"
            )
        )
        insert_stmt = text(
            "INSERT INTO temp_target_feature_ids (feature_id) VALUES (:feature_id)"
        )
        for chunk in self._iter_chunks(feature_ids, self._DELETE_CHUNK_SIZE):
            conn.execute(insert_stmt, [{"feature_id": fid} for fid in chunk])

    def _drop_temp_feature_ids(self, conn: Connection | None = None) -> None:
        active_conn = conn or self._db.connection()
        active_conn.execute(text("DROP TABLE IF EXISTS temp_target_feature_ids"))

    def _count_temp_child_rows(self, conn: Connection | str, table_name: str | None = None) -> int:
        if table_name is None:
            table_name = conn
            conn = self._db.connection()
        result = conn.execute(
            text(
                f"SELECT COUNT(*) FROM {table_name} "
                "WHERE feature_id IN (SELECT feature_id FROM temp_target_feature_ids)"
            )
        )
        return int(result.scalar() or 0)

    def _delete_feature_children_via_temp_table(
        self,
        conn: Connection | str,
        table_name: str | None = None,
        *,
        progress=None,
        pct_start: int,
        pct_end: int,
        label: str,
    ) -> int:
        if table_name is None:
            table_name = conn
            conn = self._db.connection()
        if progress:
            progress.set_progress(pct_start, label)
        row_count = self._count_temp_child_rows(conn, table_name)
        log.info(
            "remove_features_by_class deleting %s rows from %s via temp table",
            row_count,
            table_name,
        )
        t0 = time.perf_counter()
        result = conn.execute(
            text(
                f"DELETE FROM {table_name} "
                "WHERE feature_id IN (SELECT feature_id FROM temp_target_feature_ids)"
            )
        )
        if progress:
            progress.set_progress(pct_end, label)
        deleted = result.rowcount if result.rowcount is not None and result.rowcount >= 0 else row_count
        log.info(
            "remove_features_by_class deleted %s rows from %s in %.2fs",
            deleted,
            table_name,
            time.perf_counter() - t0,
        )
        return deleted

    def _delete_features_by_ids_raw(
        self,
        conn: Connection,
        feature_ids: list[int],
        *,
        progress=None,
        pct_start: int,
        pct_end: int,
    ) -> int:
        if not feature_ids:
            return 0

        total_chunks = max(1, (len(feature_ids) + self._FEATURE_DELETE_CHUNK_SIZE - 1) // self._FEATURE_DELETE_CHUNK_SIZE)
        delete_stmt = text("DELETE FROM features WHERE id IN :feature_ids").bindparams(
            bindparam("feature_ids", expanding=True)
        )
        deleted = 0
        t0 = time.perf_counter()
        log.info(
            "remove_features_by_class deleting %d rows from features in %d chunk(s)",
            len(feature_ids),
            total_chunks,
        )
        for chunk_idx, chunk in enumerate(self._iter_chunks(feature_ids, self._FEATURE_DELETE_CHUNK_SIZE), start=1):
            if chunk_idx == 1:
                log.info(
                    "remove_features_by_class starting first feature delete chunk (%d ids)",
                    len(chunk),
                )
            result = conn.execute(delete_stmt, {"feature_ids": chunk})
            deleted += result.rowcount if result.rowcount is not None and result.rowcount >= 0 else len(chunk)
            if progress:
                pct = pct_start + int(chunk_idx / total_chunks * (pct_end - pct_start))
                progress.set_progress(pct, "Deleting features...")
            if chunk_idx == 1 or chunk_idx == total_chunks or chunk_idx % 10 == 0:
                log.info(
                    "remove_features_by_class features chunk %d/%d deleted (%d ids)",
                    chunk_idx,
                    total_chunks,
                    len(chunk),
                )
        log.info(
            "remove_features_by_class deleted %s rows from features in %.2fs",
            deleted,
            time.perf_counter() - t0,
        )
        return deleted

    def remove_features_by_class(self, wsi_id: int, class_name: str, *, progress=None) -> int:
        """Delete all features (+ points + measurements) for a class. Returns deleted count.

        'Unknown' maps to NULL class_name in the DB.
        Invalidates the feature cache on success.
        """
        try:
            t0 = time.time()
            engine = self._db.get_bind()
            with engine.connect() as conn:
                conn.exec_driver_sql("PRAGMA foreign_keys = OFF")
                conn.commit()
                try:
                    with conn.begin():
                        log.info("remove_features_by_class transaction start")
                        log.info(
                            "remove_features_by_class start | wsi_id=%s class_name=%r",
                            wsi_id,
                            class_name,
                        )

                        feature_ids = self._get_feature_ids_for_class_conn(conn, wsi_id, class_name)
                        log.info(
                            "remove_features_by_class resolved %d feature ids | wsi_id=%s class_name=%r",
                            len(feature_ids),
                            wsi_id,
                            class_name,
                        )
                        if not feature_ids:
                            if progress:
                                progress.set_progress(100, "No matching objects found")
                            return 0

                        self._populate_temp_feature_ids(conn, feature_ids)
                        try:
                            log.info("remove_features_by_class deleting feature_points")
                            self._delete_feature_children_via_temp_table(
                                conn,
                                "feature_points",
                                progress=progress,
                                pct_start=20,
                                pct_end=40,
                                label="Deleting geometry points...",
                            )
                            log.info("remove_features_by_class deleting feature_measurements")
                            self._delete_feature_children_via_temp_table(
                                conn,
                                "feature_measurements",
                                progress=progress,
                                pct_start=40,
                                pct_end=80,
                                label="Deleting measurements...",
                            )
                            log.info("remove_features_by_class deleting features")
                            count = self._delete_features_by_ids_raw(
                                conn,
                                feature_ids,
                                progress=progress,
                                pct_start=80,
                                pct_end=95,
                            )
                        finally:
                            self._drop_temp_feature_ids(conn)

                    log.info("remove_features_by_class commit done")
                finally:
                    conn.exec_driver_sql("PRAGMA foreign_keys = ON")
                    conn.commit()

            self._invalidate_cache(wsi_id)
            log.info("remove_features_by_class cache invalidated")
            self._db.expire_all()
            if progress:
                progress.set_progress(100, "Removed")
            log.info(
                "Removed %d features for class '%s' in %.2fs",
                count, class_name, time.time() - t0,
            )
            return count
        except SQLAlchemyError:
            self._db.rollback()
            log.error("remove_features_by_class failed for WSI %s / class %s", wsi_id, class_name, exc_info=True)
            return 0

    def update_class_for_wsi(
        self,
        wsi_id: int,
        old_class_name: str,
        new_class_name: str,
        new_color: list[int],
    ) -> int:
        """Rename a class and update its color for all matching features.

        Handles both transferred and non-transferred features.
        Returns total number of features updated.
        """
        try:
            params = {
                "wsi_id": wsi_id,
                "old_name": old_class_name,
                "new_name": new_class_name,
                "new_color": json.dumps(new_color),
            }
            stmt_regular = text("""
                UPDATE features
                SET class_name = :new_name, classification_color = :new_color
                WHERE wsi_id = :wsi_id
                AND class_name = :old_name
                AND (is_transferred = 0 OR is_transferred IS NULL)
            """)
            stmt_transferred = text("""
                UPDATE features
                SET exported_class_name = :new_name, exported_classification_color = :new_color
                WHERE wsi_id = :wsi_id
                AND exported_class_name = :old_name
                AND is_transferred = 1
            """)

            t0 = time.time()
            r1 = self._db.execute(stmt_regular, params)
            r2 = self._db.execute(stmt_transferred, params)
            self._db.commit()

            total = (r1.rowcount or 0) + (r2.rowcount or 0)
            log.info(
                "Updated %d features '%s' → '%s' in %.2fs",
                total, old_class_name, new_class_name, time.time() - t0,
            )
            if total > 0:
                self._invalidate_cache(wsi_id)
            return total
        except SQLAlchemyError:
            self._db.rollback()
            log.error("update_class_for_wsi failed for WSI %s", wsi_id, exc_info=True)
            return 0

    def update_feature_export_info(
        self,
        wsi_id: int,
        class_name: Optional[str],
        color: Optional[list[int]],
        *,
        layer_type: str,
        donor_id: Optional[int] = None,
    ) -> None:
        """Update exported_* fields for all features of *wsi_id* by object_type."""
        obj_type = "annotation" if layer_type == "annotation" else "cell"
        try:
            values_dict = {
                "exported_class_name": class_name if class_name else None,
                "exported_classification_color": color if color else None,
            }
            upd = (
                Feature.__table__.update()
                .where(Feature.wsi_id == wsi_id, Feature.object_type == obj_type)
                .values(**values_dict)
            )
            self._db.execute(upd)
            self._db.commit()
        except Exception:
            self._db.rollback()
            log.exception("update_feature_export_info failed for WSI %s", wsi_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _invalidate_cache(self, wsi_id: int) -> None:
        if self.feature_cache_manager:
            self.feature_cache_manager.invalidate_wsi(wsi_id)
            log.debug("Invalidated feature cache for WSI %s", wsi_id)
