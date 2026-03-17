from __future__ import annotations
import uuid

"""Service to export positive annotations and detections from a WSI into a
GeoJSON file that can be imported by QuPath.
"""

from pathlib import Path
import orjson as json  # faster (≈5-10×) than stdlib json
from typing import Any
import logging
from sqlalchemy.orm import Session, selectinload
from sqlalchemy import select, func

# Progress reporting helper (logic layer)
from .progress import ProgressReporter
from .geojson_guard import CellAudit, LossMode, sanitize_geojson_geometry
from ..db import models as m


log = logging.getLogger(__name__)


class ExportService:
    """Business-logic helper for GeoJSON export."""

    def __init__(self, session: Session):
        self.session = session

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    
    def _build_geometry(self, geometry_data: Any, *, fallback_type: str = "Polygon") -> dict[str, Any]:
        try:
            if isinstance(geometry_data, list):
                geometry_data = {"type": fallback_type, "coordinates": geometry_data}
            result = sanitize_geojson_geometry(geometry_data)
            if result.geometry is None:
                return {"type": fallback_type, "coordinates": []}
            return result.geometry
        except Exception as e:
            log.error("Error parsing geometry before export: %s", e)
            return {"type": fallback_type, "coordinates": []}

    def _create_feature(
        self,
        id: str | int,
        object_type: str,
        classification_name: str,
        color: list[int] | dict[str, Any] | None,
        coordinates: Any,
        nucleus_coords: Any,
        measurements: Any = None,
    ) -> dict:
        """Build a QuPath-compatible GeoJSON Feature dict.

        Args:
            id: UUID string identifying this feature (must not be None).
            object_type: "annotation" | "cell" | other.
            classification_name: Class label (must not be None).
            color: [R, G, B] list (must not be None).
            coordinates: GeoJSON geometry JSON string for cell/annotation boundary.
            nucleus_coords: GeoJSON geometry JSON string for nucleus (cell only).
            measurements: Iterable of FeatureMeasurement with .name/.value.
        """
        safe_measurements = {m.name: m.value for m in measurements} if measurements else {}
        if isinstance(color, list) and len(color) >= 3:
            safe_color = [int(color[0]), int(color[1]), int(color[2])]
        elif isinstance(color, dict):
            safe_color = [
                int(color.get("r", 128)),
                int(color.get("g", 128)),
                int(color.get("b", 128)),
            ]
        else:
            safe_color = [128, 128, 128]
        geometry = self._build_geometry(coordinates, fallback_type="Polygon")
        nucleus_geometry = self._build_geometry(nucleus_coords, fallback_type="Polygon")
        has_nucleus = bool(nucleus_geometry.get("coordinates"))

        if object_type == "annotation":
            feature = {
                "type": "Feature",
                "id": id,
                "geometry": geometry,
                "properties": {
                    "objectType": object_type,
                    "classification": {
                        "name": classification_name,
                        "color": safe_color
                    }
                }
            }
        elif object_type == "cell":
            feature = {
                "type": "Feature",
                "id": id,
                "geometry": geometry,
                "properties": {
                    "objectType": object_type,
                    "classification": {
                        "name": classification_name,
                        "color": safe_color
                    },
                    "measurements": safe_measurements
                }
            }
            if has_nucleus:
                feature["nucleusGeometry"] = nucleus_geometry
        else:
            # Fallback for unknown object types (treat as generic feature)
            feature = {
                "type": "Feature",
                "id": id,
                "geometry": geometry,
                "properties": {
                    "objectType": object_type,
                    "classification": {
                        "name": classification_name,
                        "color": safe_color
                    },
                    "measurements": safe_measurements
                }
            }

        return feature

    def export_geojson(
        self,
        wsi_id: int,
        project_root: Path,
        *,
        filename: str | None = None,
        progress: ProgressReporter | None = None,
        allowed_classes: set[str] | None = None,
        loss_mode: LossMode = "strict",
    ) -> Path:
        """Export *wsi_id* to `<WSI>_exported.geojson`.

        Parameters
        ----------
        wsi_id
            ID of the slide to export.
        project_root
            Directory where *project.qpproj* resides; the resulting file will be
            created next to it.
        filename
            Optional custom filename for the exported GeoJSON file.
        progress
            Optional progress reporter for tracking export progress.
        allowed_classes
            Optional set of class names to export. If None, all classes are exported.
        Returns
        -------
        Path
            Absolute path to the written GeoJSON file.
        """
        wsi: m.WsiFile | None = self.session.get(m.WsiFile, wsi_id)
        if wsi is None:
            raise ValueError(f"WSI {wsi_id} not found")

        # ---------- Stream-write FeatureCollection ----------
        # Determine output path
        if filename:
            out_path = Path(project_root) / filename
        else:
            slide_name = Path(wsi.path).stem
            out_path = Path(project_root) / f"{slide_name}_exported.geojson"

        # Lightweight COUNT for progress bar
        total = self.session.scalar(
            select(func.count()).select_from(m.Feature).where(m.Feature.wsi_id == wsi_id)
        ) or 1

        if progress:
            progress.set_progress(5, "Writing GeoJSON…")

        query = (
            select(m.Feature)
            .where(m.Feature.wsi_id == wsi_id)
            .options(selectinload(m.Feature.measurements))
            .execution_options(yield_per=500)
        )

        audit = CellAudit(stage="export", mode=loss_mode)
        try:
            with out_path.open("wb") as fh:
                fh.write(b'{"type":"FeatureCollection","features":[')
                first = True

                for idx, feat in enumerate(self.session.scalars(query), 1):
                    if progress and not progress.active:
                        raise RuntimeError("Export cancelled by user")

                    # Determine effective class name and color (same logic as get_wsi_classes)
                    if feat.is_transferred:
                        effective_class = feat.exported_class_name if feat.exported_class_name else feat.class_name
                        effective_color = feat.exported_classification_color if feat.exported_classification_color else feat.classification_color
                    else:
                        effective_class = feat.class_name
                        effective_color = feat.classification_color

                    # Determine geometry source based on transfer status
                    # Transferred features use exported_* fields (transformed coordinates)
                    # Regular features use geometry_json/nucleus_json (original coordinates)
                    if feat.is_transferred:
                        geom_to_export = feat.exported_geometry_json or feat.geometry_json
                        nucleus_to_export = feat.exported_nucleus_json or feat.nucleus_json or ""
                    else:
                        geom_to_export = feat.geometry_json or feat.exported_geometry_json
                        nucleus_to_export = feat.nucleus_json or feat.exported_nucleus_json or ""

                    # QuPath requires id to be a non-null string (UUID).
                    # guid_qupath is nullable for migrated features -> generate a fallback.
                    export_id = feat.guid_qupath if feat.guid_qupath else str(uuid.uuid4())

                    # QuPath requires classification.name to be a non-null string.
                    safe_class = effective_class if effective_class else "Unknown"

                    # QuPath requires color to be a non-null list.
                    safe_color = effective_color if effective_color else [128, 128, 128]
                    # Normalize object_type: old imports may have stored outer GeoJSON
                    # "type":"Feature" as object_type. QuPath only accepts known types.
                    _VALID_TYPES = {"annotation", "cell", "detection", "tile", "point"}
                    raw_type = feat.object_type or "cell"
                    safe_type = raw_type if raw_type in _VALID_TYPES else "cell"
                    is_cell = safe_type == "cell"
                    if is_cell:
                        audit.seen += 1

                    # Filter by class if allowed_classes is specified
                    if allowed_classes is not None and effective_class not in allowed_classes:
                        if is_cell:
                            audit.skipped_by_class += 1
                            if loss_mode == "strict":
                                raise ValueError(
                                    "export: strict mode forbids class-filter cell drops"
                                )
                        continue

                    if not geom_to_export:
                        if is_cell:
                            audit.skipped_missing_geometry += 1
                            if loss_mode == "strict":
                                raise ValueError(
                                    f"export: strict mode found cell {feat.id} without geometry"
                                )
                        log.debug("Skipping feature %s (wsi=%d): no geometry", feat.id, wsi_id)
                        continue

                    geom_res = sanitize_geojson_geometry(geom_to_export)
                    if geom_res.repaired:
                        audit.repaired_geometry += 1
                    if geom_res.geometry is None:
                        if is_cell:
                            audit.skipped_invalid_geometry += 1
                            if loss_mode == "strict":
                                raise ValueError(
                                    f"export: strict mode found invalid cell geometry id={feat.id}"
                                )
                        continue

                    nucleus_payload: Any = ""
                    if nucleus_to_export:
                        nucleus_res = sanitize_geojson_geometry(nucleus_to_export)
                        if nucleus_res.repaired:
                            audit.repaired_geometry += 1
                        if nucleus_res.geometry is not None:
                            nucleus_payload = nucleus_res.geometry

                    feature_dict = self._create_feature(
                        id=export_id,
                        object_type=safe_type,
                        classification_name=safe_class,
                        color=safe_color,
                        coordinates=geom_res.geometry,
                        nucleus_coords=nucleus_payload,
                        measurements=feat.measurements,
                    )

                    if not first:
                        fh.write(b",")
                    fh.write(json.dumps(feature_dict))  # orjson returns bytes
                    first = False

                    if is_cell:
                        audit.written += 1

                    if progress and idx % 100 == 0:
                        pct = 5 + int(90 * idx / total)
                        progress.set_progress(pct, f"Processed {idx}/{total}…")

                fh.write(b"]}")
        except Exception:
            try:
                if out_path.exists():
                    out_path.unlink()
            except Exception:
                pass
            raise

        audit.assert_loss_policy()
        log.info("[GeoJSON export audit] %s", audit.to_dict())

        if progress:
            progress.set_progress(100, "Done")
        return out_path
