"""Full-featured QuPath GeoJSON parser and exporter.

This module complements the existing simplistic `qupath_parser` by
supporting *all* fields present in modern QuPath GeoJSON exports.  It
stores data in the normalised Feature/FeaturePoint/FeatureMeasurement
schema and is able to export the same structure with updated
coordinates after WSI alignment.

Design goals
------------
1. *Streaming* parsing – large files (>100 MB) should not be fully
   loaded into memory.  We parse feature-by-feature.
2. *Lossless* – every input field is preserved in the database and
   reproduced verbatim (except updated coordinates) on export.
3. *Extensibility* – new properties will be automatically captured via
   the flexible key-value measurement table.

This initial commit provides a *skeleton* implementation with clear
entry points and a reusable GeoJSON *template* reflecting the typical
QuPath structure.  Detailed parsing / export logic will be
incrementally filled in subsequent commits.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Callable
import json
from decimal import Decimal

from sqlalchemy.orm import Session
from sqlalchemy.exc import OperationalError
from sqlalchemy import text

from ..db.session import SessionLocal  # project helper returning Session
from ..db import models as m
from .geojson_guard import CellAudit, LossMode, sanitize_geojson_geometry
import logging


# try:
#     import ijson  # type: ignore
#     _HAVE_IJSON = True
# except ImportError:  # pragma: no cover
#     _HAVE_IJSON = False

# Package imports
# from ..logging import get_logger  

# Models are imported lazily in other layers; this module only returns plain dicts
# to avoid tight coupling with DB layer.


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GeoJSON template
# ---------------------------------------------------------------------------

# GEOJSON_TEMPLATE: Dict[str, Any] = {
#     "$schema": "resources/geojson-schema_1.0.0.json",
#     "type": "FeatureCollection",
#     "creator": "QuPath 0.x",  # will be filled with actual version if known
#     "components": [
#         {
#             "name": "detections",
#             "version": "0.0.1"
#         }
#     ],
#     "image": {
#         "name": "<WSI filename>",
#         "cols": 0,
#         "rows": 0,
#         "pixelSize": {
#             "accuracy": "GOOD",
#             "unit": "µm",
#             "value": 0.25
#         },
#     },
#     "features": []  # list[Feature] – will be populated on export
# }

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_qupath_project(project_path: Path, *, include_geojson_data: bool = True) -> List[dict]:
    """Parse a QuPath 0.4.x project using companion GeoJSON files.

    Returns
    -------
    list[dict]
        One entry per image::

            {
                "image_name": str,
                "uri": str | None,
                "annotations": [ {...}, ... ],
                "detections":  [ {...}, ... ],
            }
    """
    log.info("Parsing QuPath project via GeoJSON files: %s", project_path)
    log.debug("parse_qupath_project: reading %s", project_path)
    if not project_path.exists():
        log.debug("Provided project path does not exist: %s", project_path)
    else:
        log.debug("Project file size: %d bytes", project_path.stat().st_size)
    return _parse_geojson_files(
        project_path,
        include_geojson_data=include_geojson_data,
    )


# -----------------------------------------------------------------------------
# Future paquo-based implementation stub
# -----------------------------------------------------------------------------
# todo implement paquo based parser
# def parse_with_paquo(project_path: Path):
#     """Placeholder for paquo ≥1.0 integration.

#     When a compatible paquo release becomes available, this function should be
#     implemented and `parse_qupath_project` may delegate to it based on a feature
#     flag or runtime detection.
#     """
#     raise NotImplementedError(
#         "paquo ≥1.0 not available; direct parser is used instead"
#     )


# -----------------------------------------------------------------------------
# Internal helpers for the direct parser
# -----------------------------------------------------------------------------

# def _parse_qpdata_direct(project_path: Path) -> Tuple[List[dict], List[dict]]:
#     """Parse .qpdata archives inside the given QuPath project.

#     This is a *WORK-IN-PROGRESS* implementation. It discovers image subfolders,
#     opens each *data.qpdata* (ZIP), reads *hierarchy.json*, *metadata.json* and
#     GeoJSON layers, then maps them to internal models.
#     """
#     annotations: List[dict] = []
#     detections: List[dict] = []

#     # TODO: discover images (subfolders named 1, 2, …) next to project.qpproj
#     project_dir = project_path.parent
#     for sub in project_dir.iterdir():
#         if not sub.is_dir():
#             continue
#         qpdata_file = sub / "data.qpdata"
#         if not qpdata_file.exists():
#             continue
#         logger.debug("Processing %s", qpdata_file)
#         _anns, _dets = _extract_qpdata(qpdata_file)
#         annotations.extend(_anns)
#         detections.extend(_dets)

#     return annotations, detections


# def _extract_qpdata(qpdata_file: Path) -> Tuple[List[dict], List[dict]]:
#     """Extract a single .qpdata archive and convert its contents."""
#     anns: List[dict] = []
#     dets: List[dict] = []

#     with zipfile.ZipFile(qpdata_file) as zf:
#         # hierarchy.json contains annotation tree
#         with zf.open("hierarchy.json") as fp:
#             hierarchy = json.load(fp)
#         # metadata.json contains image-level info (not yet used)
#         # geojson layers are in objects/ folder inside the zip
#         # TODO: parse hierarchy, iterate over geojson files, map to models
#         logger.debug("Loaded hierarchy with %d nodes", len(hierarchy))
#         # Placeholder: implementation forthcoming

#     return anns, dets



def _get_filename_from_uri(uri: str) -> str:
    """
    return filename from uri example get_filename_from_uri("file:///D:/Science/TEST_SERGII/D2-40_947.16_1.2_20x.vsi")
    'D2-40_947.16_1.2_20x.vsi'
    """
    from urllib.parse import urlparse, unquote
    from pathlib import Path

    if uri.startswith("file:"):
        parsed = urlparse(uri)
        path = unquote(parsed.path)          # %20 → пробіли тощо
        # Windows: urlparse дає "/D:/folder/file"; прибираємо початковий "/"
        if path.startswith("/") and path[2:3] == ":":
            path = path[1:]
        return Path(path).name

    return Path(uri).name

def _parse_geojson_files(project_path: Path, *, include_geojson_data: bool = True) -> List[dict]:
    """Return per-image structures with optional annotations/detections."""
    try:
        project_json = json.loads(project_path.read_text(encoding="utf-8"))
        log.info(
            "Loaded project.json with %d images",
            len(project_json.get("images", [])),
        )
    except Exception as exc:
        log.error("Failed to read %s: %s", project_path, exc)
        return []

    images = project_json.get("images", [])
    project_dir = project_path.parent

    image_entries: dict[str, dict] = {}

    for img in images:
        image_name = img.get("imageName") or img.get("metadata", {}).get("name")
        if not image_name:
            continue
        image_uri = img.get("imageUri") or img.get("serverBuilder", {}).get("uri")
        image_file_name = _get_filename_from_uri(image_uri)

        if image_name not in image_entries:
            image_entries[image_name] = {
                "image_name": image_name,
                "uri": image_uri,
                "server_metadata": img.get("serverBuilder", {}).get("metadata") or {},
                "image_entry": img,
                "annotations": [],
                "detections": [],
            }

        if not image_uri:
            log.debug(
                "Image %s has no URI field; will be skipped in import",
                image_name,
            )
        if not include_geojson_data:
            continue
        # geojson_candidates = [
        #     project_dir / f"{Path(image_name).stem}.geojson",
        #     project_dir / f"{image_file_name}.geojson",
        #     project_dir / f"{image_name}.geojson",  # fallback (rare)
        # ]
        geojson_candidates = [
            # <stem>.geojson next to project.qpproj
            project_dir / f"{Path(image_name).stem}.geojson",
            # full filename variant (safe on any OS because image_file_name is already just a name)
            project_dir / f"{image_file_name}.geojson",
            # fallback – image_name may contain sub-dirs on some OS, use only the basename
            project_dir / f"{Path(image_name).name}.geojson",
        ]

        geojson_path = next((p for p in geojson_candidates if p.exists()), None)

        if geojson_path is None:
            # Log missing GeoJSON but still create an image entry without annotations/detections.
            log.warning(
                "GeoJSON not found for image %s (tried %s) – importing slide only",
                image_name,
                ", ".join(str(p) for p in geojson_candidates),
            )
            log.debug(
                "GeoJSON not found for image %s: candidates=%s uri=%s image_file_name=%s",
                image_name,
                geojson_candidates,
                image_uri,
                image_file_name,
            )
 
            # No further processing required for this image
            continue

        try:
            geo = json.loads(geojson_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.error("Failed to parse %s: %s", geojson_path, exc)
            continue

        if geo.get("type") != "FeatureCollection":
            log.warning("%s is not a FeatureCollection", geojson_path)
            continue

        if image_name not in image_entries:
            image_entries[image_name] = {"image_name": image_name, "uri": image_uri, "annotations": [], "detections": []}

        for feat in geo.get("features", []):
            geom = feat.get("geometry")
            props = feat.get("properties", {})
            if not geom:
                continue
            obj_type = props.get("objectType", "annotation").lower()
            entry = {
                "image_name": image_name,
                "geometry": geom,
                "properties": props,
            }
            if obj_type == "annotation":
                image_entries[image_name]["annotations"].append(entry)
            elif obj_type in {"detection", "cell"}:  # treat QuPath cell detections
                # Determine class / positivity.  QuPath ≥0.4 stores classification as
                # either a *string* or a *dict* {"name": str, ...}.
                cls_field = props.get("classification") or props.get("name", "")
                if isinstance(cls_field, dict):
                    # Robustly extract class name; fall back to empty string if missing/None
                    class_name = cls_field.get("name") or ""
                else:
                    # Convert to string while safely handling None values
                    class_name = str(cls_field) if cls_field is not None else ""

                # Determine positivity flag – QuPath ≥0.4 usually provides a Boolean `isPositive`.
                # Older / customised projects encode it via classification name ("Positive" / "Negative").
                if "isPositive" in props:
                    is_pos = bool(props["isPositive"])  # Already proper bool
                else:
                    cls_lower = class_name.lower().strip()
                    # accept "positive", "positive cell", etc.
                    is_pos = cls_lower.startswith("positive")
                # is_pos = props.get("isPositive") is True          # явний boolean із GeoJSON
                # if is_pos is None:
                #     name = str(props.get("classification") or "").lower()
                #     is_pos = name.startswith("positive")

                # Extract centroid – Points already give (x,y); Polygons need Shapely
                if geom["type"] == "Point":
                    x, y = geom["coordinates"]
                else:
                    try:
                        from shapely.geometry import shape as _shape

                        centroid = _shape(geom).centroid
                        x, y = centroid.x, centroid.y
                    except Exception as exc:  # pragma: no cover – log & skip
                        log.warning("Failed to compute centroid for %s: %s", class_name, exc)
                        continue

                # Prepare nucleus / boundary geometries as JSON strings
                nucleus_geojson_str = json.dumps(geom, separators=(",", ":"))
                boundary_geom = props.get("bounds") or props.get("boundary")
                boundary_geojson_str = (
                    json.dumps(boundary_geom, separators=(",", ":")) if boundary_geom else None
                )
                radius = props.get("radiusMicrons") or props.get("radius")

                entry.update({
                    "x": x,
                    "y": y,
                    "class": class_name,
                    "is_positive": is_pos,
                    "nucleus_geojson": nucleus_geojson_str,
                    "boundary_geojson": boundary_geojson_str,
                    "radius": radius,
                    "area": props.get("area"),
                })
                image_entries[image_name]["detections"].append(entry)
            else:
                # Unsupported / unknown object type – ignore for now
                continue
        ann_cnt = len(image_entries[image_name]["annotations"])
        det_cnt = len(image_entries[image_name]["detections"])
        log.info(
            "Parsed %d annotations, %d detections from %s",
            ann_cnt,
            det_cnt,
            geojson_path,
        )
        log.debug(
            "%s: %d annotations, %d detections parsed from %s",
            image_name,
            ann_cnt,
            det_cnt,
            geojson_path,
        )

    return list(image_entries.values())



def import_geojson(
    path: Path,
    wsi_id: int,
    *,
    session: Optional[Session] = None,
    allowed_classes: Optional[Set[str]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    pct_start: int = 0,
    pct_span: int = 100,
    cancel_flag: Optional[Callable[[], bool]] = None,
    commit_batches: bool = True,
    loss_mode: LossMode = "strict",
) -> dict[str, int]:
    """Parse *path* and persist all features for *wsi_id* using streaming IO.

    For files >80 MB the traditional ``json.load`` becomes memory-intensive and
    slow.  When *ijson* is available we iterate over ``features.item`` and
    batch-commit to the database which typically gives a 3-5× speed-up and
    dramatically reduces peak RAM.
    """
    ses = session or SessionLocal()
    cell_audit = CellAudit(stage="import", mode=loss_mode)

    # For now we skip altering PRAGMA settings because they may collide with
    # outer transactions.  Streaming parse + batched commits already give a
    # noticeable speed-up.
    owns_session = session is None

    feat_iter: Iterable[Dict[str, Any]]
    header: Dict[str, Any] = {}

    try:
        import ijson  # type: ignore

        _HAS_IJSON = True
    except ImportError:  # pragma: no cover – dev env without ijson
        _HAS_IJSON = False

    log.debug(
        "import_geojson: _HAS_IJSON=%s, path=%s, wsi_id=%d",
        _HAS_IJSON,
        path,
        wsi_id,
    )

    FILESIZE_THRESHOLD = 80 * 1024 * 1024  # 80 MB
    file_size = path.stat().st_size if path.exists() else 0

    if not _HAS_IJSON and file_size > FILESIZE_THRESHOLD:
        raise RuntimeError(
            "GeoJSON larger than 80 MB requires the 'ijson' package for streaming parsing. "
            "Please install it via 'pip install ijson' or process smaller files."
        )

    # ------------------------------------------------------------------
    # SQLite PRAGMA tuning (journal_mode=WAL, synchronous=OFF) – speeds up
    # massive INSERTs by 2-3×.  We detect SQLite via the SQLAlchemy engine
    # and temporarily switch settings, restoring them in the final block.
    # ------------------------------------------------------------------
    _pragma_changed = False
    _orig_journal = None
    _orig_sync = None
    _indexes_dropped = False
    total_features = None
    bind = ses.get_bind()
    if owns_session and bind and bind.dialect.name == "sqlite":
        try:
            with bind.connect() as conn:
                _orig_journal = conn.execute(text("PRAGMA journal_mode")).scalar()
                _orig_sync = conn.execute(text("PRAGMA synchronous")).scalar()
                conn.execute(text("PRAGMA journal_mode=WAL"))
                conn.execute(text("PRAGMA synchronous=OFF"))
            _pragma_changed = True
            log.debug("SQLite PRAGMA tweaked for bulk import (WAL/OFF)")
        except OperationalError as exc:
            log.warning("SQLite PRAGMA tuning skipped (database busy): %s", exc)
        except Exception:  # noqa: BLE001 – non-critical
            log.warning("Could not adjust SQLite PRAGMA settings", exc_info=True)

    if owns_session and bind and bind.dialect.name == "sqlite":
        # Drop heavy indexes to reduce insert overhead
        try:
            with bind.connect() as conn:
                conn.execute(text("DROP INDEX IF EXISTS ix_feature_points_feature_id"))
                conn.execute(text("DROP INDEX IF EXISTS ix_feature_points_feature_id_is_nucleus_seq"))
                conn.execute(text("DROP INDEX IF EXISTS ix_feature_measurements_feature_id"))
            _indexes_dropped = True
            log.debug("Dropped feature_points/measurements indexes for fast import")
        except OperationalError as exc:
            _indexes_dropped = False
            log.warning("Skipping index drop optimization (database busy): %s", exc)
        except Exception:
            _indexes_dropped = False
            log.warning("Could not drop indexes before import", exc_info=True)

    if _HAS_IJSON:
        # First pass: count total features to enable accurate %.
        with path.open("rb") as _cnt_f:
            try:
                total_features = sum(1 for _ in ijson.items(_cnt_f, "features.item"))
            except Exception:
                total_features = None

        # Second pass: actual iteration for storage
        feat_file = path.open("rb")
        feat_iter = ijson.items(feat_file, "features.item")
        log.debug("using ijson for parsing geojson")
        # NOTE: feat_file will be closed automatically when generator finishes.
    else:
        # Fallback to standard json.load – only safe for files smaller than threshold.
        with path.open("r", encoding="utf-8") as f:
            data: Dict[str, Any] = json.load(f)
        header = {k: v for k, v in data.items() if k != "features"}
        feat_iter = data.get("features", [])

    _store_header_metadata(header, wsi_id, ses)

    BATCH_SIZE = 1000
    batch_counter = 0
    # total_features already determined for ijson case. For list, len() works.
    if total_features is None:
        try:
            total_features = len(feat_iter)  # type: ignore[arg-type]
        except TypeError:
            total_features = None

    processed_rows = 0
    processed = 0  # total features flushed to DB so far

    _points_bulk: List[m.FeaturePoint] = []
    _meas_bulk: List[m.FeatureMeasurement] = []

    def _maybe_progress() -> None:
        if not progress_cb:
            return
        if total_features:
            # Avoid long initial flat-line when total is very large.
            pct_calc = int((processed_rows * pct_span) / total_features)
            # Ensure at least 1 % once something processed.
            if processed_rows and pct_calc == 0:
                pct_calc = 1
            pct = pct_start + pct_calc
            msg = f"GeoJSON {path.name}: {processed_rows}/{total_features}"
        else:
            # Cannot compute percentage – approximate: +1 % every 200 rows
            pct_calc = int(processed_rows / 200)  # finer-grained, 0→100 over 20k rows
            pct = pct_start + min(pct_calc, pct_span - 1)  # keep below 100 %
            msg = f"GeoJSON {path.name}: {processed_rows} rows …"
            log.debug(f"GeoJSON {path.name}: {processed_rows} rows …")
        progress_cb(pct, msg)

    for feat in feat_iter:
        props = feat.get("properties", {}) if isinstance(feat, dict) else {}
        obj_type = str(props.get("objectType") or "annotation")
        is_cell = obj_type == "cell"
        if is_cell:
            cell_audit.seen += 1

        if allowed_classes:
            cls_field = props.get("classification") or props.get("name", "")
            if isinstance(cls_field, dict):
                # Robustly extract class name; fall back to empty string if missing/None
                class_name = cls_field.get("name") or ""
            else:
                # Convert to string while safely handling None values
                class_name = str(cls_field) if cls_field is not None else ""

            # Skip feature if its class is not allowed (case-insensitive)
            if (class_name or "").lower().strip() not in allowed_classes:
                # Skip feature that is not in allowed set
                if is_cell:
                    cell_audit.skipped_by_class += 1
                    if loss_mode == "strict":
                        raise ValueError(
                            "import: strict mode forbids class-filter cell drops"
                        )
                continue

        try:
            stored, repaired = _store_feature(feat, wsi_id, ses, _points_bulk, _meas_bulk)
        except ValueError:
            if is_cell:
                cell_audit.skipped_invalid_geometry += 1
                if loss_mode == "strict":
                    raise
            continue

        if stored and is_cell:
            cell_audit.written += 1
            if repaired:
                cell_audit.repaired_geometry += 1

        batch_counter += 1
        processed_rows += 1

        if processed_rows % 500 == 0:
            _maybe_progress()
        if cancel_flag and cancel_flag():
            raise RuntimeError("Import cancelled by user")

        if batch_counter >= BATCH_SIZE:
            # Bulk-insert collected points / measurements first
            if _points_bulk:
                ses.bulk_save_objects(_points_bulk)
                _points_bulk.clear()
            if _meas_bulk:
                ses.bulk_save_objects(_meas_bulk)
                _meas_bulk.clear()
            if commit_batches:
                ses.commit()
            else:
                ses.flush()
            processed += batch_counter
            log.debug(
                "Stored %d features for WSI %d so far …",
                processed,
                wsi_id,
            )
            batch_counter = 0

    # commit remaining
    if _points_bulk:
        ses.bulk_save_objects(_points_bulk)
    if _meas_bulk:
        ses.bulk_save_objects(_meas_bulk)
    if commit_batches:
        ses.commit()
    else:
        ses.flush()
    processed += batch_counter

    _maybe_progress()
    log.debug(
        "Finished import_geojson: total features stored %d for WSI %d",
        processed_rows,
        wsi_id,
    )
    cell_audit.assert_loss_policy()
    log.info("[GeoJSON import audit] %s", cell_audit.to_dict())

    # Restore PRAGMA if we touched them
    try:
        if owns_session and _pragma_changed and bind and bind.dialect.name == "sqlite":
            with bind.connect() as conn:
                if _orig_journal is not None:
                    conn.execute(text(f"PRAGMA journal_mode={_orig_journal}"))
                if _orig_sync is not None:
                    conn.execute(text(f"PRAGMA synchronous={_orig_sync}"))
            log.debug("SQLite PRAGMA restored to original values")
    except OperationalError as exc:
        log.warning("SQLite PRAGMA restore skipped (database busy): %s", exc)
    except Exception:  # noqa: BLE001
        log.warning("Failed to restore SQLite PRAGMA", exc_info=True)

    # Recreate indexes if they were dropped
    if owns_session and bind and bind.dialect.name == "sqlite" and _indexes_dropped:
        try:
            with bind.connect() as conn:
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_feature_points_feature_id ON feature_points(feature_id)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_feature_points_feature_id_is_nucleus_seq ON feature_points(feature_id, is_nucleus, seq)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_feature_measurements_feature_id ON feature_measurements(feature_id)"))
            log.debug("Recreated indexes after import")
        except OperationalError as exc:
            log.warning("Skipping index recreation (database busy): %s", exc)
        except Exception:
            log.warning("Failed to recreate indexes after import", exc_info=True)

    # No PRAGMA restoration needed; we didn't modify them when an outer session
    # was provided.

    if session is None:
        ses.close()

    return cell_audit.to_dict()


def export_geojson(wsi_id: int, *, session: Optional[Session] = None) -> Dict[str, Any]:
    """Reconstruct GeoJSON for *wsi_id* with updated coordinates.

    Returns a Python dict ready for `json.dumps`.
    """
    ses = session or SessionLocal()
    # clone template
    geo: Dict[str, Any] = json.loads(json.dumps(GEOJSON_TEMPLATE))
    wsi: m.WsiFile = ses.get(m.WsiFile, wsi_id)  # type: ignore[arg-type]
    geo["image"]["name"] = Path(wsi.path).name if wsi else "unknown"

    geo["features"] = [
        _feature_to_geojson(feat) for feat in ses.query(m.Feature).filter_by(wsi_id=wsi_id)
    ]
    if session is None:
        ses.close()
    return geo

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _store_header_metadata(header: Dict[str, Any], wsi_id: int, ses: Session) -> None:
    """Persist optional header metadata (currently no-op)."""
    # For now we ignore header details; could store in a dedicated table
    # later if needed.
    return None


def _extract_coords(coords):
    """Extract (x, y) coordinate pairs from nested GeoJSON coordinate structure.
    
    Handles:
    - Simple list of [x, y] or [x, y, z]
    - Nested lists (Polygon, MultiPolygon)
    
    Returns list of (x, y) tuples.
    """
    result = []
    
    # Check if this is a coordinate pair (not a list of lists)
    if coords and isinstance(coords[0], (int, float)):
        # This is a single coordinate: [x, y] or [x, y, z]
        return [(float(coords[0]), float(coords[1]))]
    
    # This is a list of coordinates or nested structure
    for item in coords:
        if isinstance(item, list):
            if item and isinstance(item[0], (int, float)):
                # This is a coordinate pair [x, y] or [x, y, z]
                result.append((float(item[0]), float(item[1])))
            else:
                # This is a nested list, recurse
                result.extend(_extract_coords(item))
    
    return result


def _store_feature(
    feat: Dict[str, Any],
    wsi_id: int,
    ses: Session,
    points_bulk: List[m.FeaturePoint],
    meas_bulk: List[m.FeatureMeasurement],
) -> tuple[bool, bool]:
    """Convert *feat* dict into Feature + related rows and add to session."""
    props = feat.get("properties", {}) if isinstance(feat, dict) else {}
    obj_type = str(props.get("objectType", "annotation"))

    geom_res = sanitize_geojson_geometry(feat.get("geometry"))
    if geom_res.geometry is None:
        raise ValueError("invalid geometry")

    nuc_res = sanitize_geojson_geometry(feat.get("nucleusGeometry") or feat.get("nucleusgeometry"))
    repaired = bool(geom_res.repaired or nuc_res.repaired)

    def _to_float(o):
        if isinstance(o, Decimal):
            return float(o)
        raise TypeError

    cls_obj = props.get("classification")
    if not isinstance(cls_obj, dict):
        cls_obj = {}

    feature = m.Feature(
        wsi_id=wsi_id,
        object_type=obj_type,
        # store QuPath GUID if present
        guid_qupath=str(feat.get("id")) if feat.get("id") is not None else None,
        class_name=cls_obj.get("name"),
        classification_color=props.get("color") or cls_obj.get("color"),
        geometry_json=json.dumps(geom_res.geometry, default=_to_float),
        nucleus_json=json.dumps(nuc_res.geometry, default=_to_float) if nuc_res.geometry else None,
    )
    # Add to session early so it gets an id for FK use
    ses.add(feature)
    ses.flush()  # assign feature.id

    # Geometry – outer polygon
    geom = geom_res.geometry

    # Store polygon points - extract coordinates handling various GeoJSON structures
    coords = geom.get("coordinates", [])
    
    # Extract coordinate pairs from the geometry
    coord_pairs = _extract_coords(coords)
    
    for seq, (x, y) in enumerate(coord_pairs):
        points_bulk.append(
            m.FeaturePoint(
                feature_id=feature.id,
                x_orig=x,
                y_orig=y,
                seq=seq,
                is_nucleus=False,
            )
        )

    # Optional nucleusGeometry – inner ring representing nucleus boundary
    nuc_geom = nuc_res.geometry
    if nuc_geom and nuc_geom.get("coordinates"):
        nuc_coords = nuc_geom.get("coordinates", [])
        nuc_coord_pairs = _extract_coords(nuc_coords)
        
        for seq, (x, y) in enumerate(nuc_coord_pairs):
            points_bulk.append(
                m.FeaturePoint(
                    feature_id=feature.id,
                    x_orig=x,
                    y_orig=y,
                    seq=seq,
                    is_nucleus=True,
                )
            )

    # Determine measurement list (QuPath stores them at top-level in "measurements"
    # but older versions used properties["measurements"].  Support both.
    try:
        meas_dict = feat["properties"].get("measurements")
    except Exception:
        meas_dict = {}
    # meas_list = feat.properties.get("measurements") or []

    if meas_dict:
        # log.debug("found %d measurements for feature", len(meas_dict))

        # Measurements – dynamic key/value pairs
        for name, value in meas_dict.items():
            # QuPath measurements are typically dicts with numeric 'value'.
            # Ensure we always store a non-null *float*; skip if conversion fails.
         
            try:
                value = float(value)
            except (TypeError, ValueError): 
                # If not convertible, store 0.0 to satisfy NOT NULL constraint
                value = 0.0

            meas_bulk.append(
                m.FeatureMeasurement(feature_id=feature.id, name=name, value=value)
            )

    # Flush again so measurement FKs are assigned if needed
    ses.flush()
    return True, repaired


def _add_points(feature_id: int, geom: Dict[str, Any], *, is_nucleus: bool, ses: Session) -> None:
    """Store coordinates from *geom* (Polygon or MultiPolygon)."""
    coords_iter: Iterable = []
    if not geom:
        return
    typ = geom.get("type")
    if typ == "Polygon":
        coords_iter = geom["coordinates"]
    elif typ == "MultiPolygon":
        for poly in geom["coordinates"]:
            coords_iter.extend(poly)  # type: ignore[attr-defined]
    else:
        return  # unsupported geometry types (Point, etc.) – TBD

    seq = 0
    for ring in coords_iter:
        for x, y in ring:
            ses.add(
                m.FeaturePoint(
                    feature_id=feature_id,
                    is_nucleus=is_nucleus,
                    seq=seq,
                    x_orig=float(x),
                    y_orig=float(y),
                )
            )
            seq += 1


def _feature_to_geojson(feature: m.Feature) -> Dict[str, Any]:
    """Convert Feature ORM object back to GeoJSON dict."""
    feat_dict = {
        "type": "Feature",
        "geometry": json.loads(feature.geometry_json),
        "properties": {
            "objectType": feature.object_type,
            "classification": {
                "name": feature.class_name,
                "color": feature.classification_color,
            },
        },
    }
    if feature.nucleus_json:
        feat_dict["properties"]["nucleusGeometry"] = json.loads(feature.nucleus_json)

    # attach measurements
    if feature.measurements:
        feat_dict["properties"]["measurements"] = [
            {"name": m_.name, "value": m_.value} for m_ in feature.measurements
        ]
    return feat_dict

__all__ = [
    "import_geojson",
    "export_geojson",
    "GEOJSON_TEMPLATE",
]

