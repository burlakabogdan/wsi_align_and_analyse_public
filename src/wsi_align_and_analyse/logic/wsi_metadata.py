from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.orm import Session

from ..db.models import WsiImportedMetadata
from ..wsi.importer import WSIImporter
from ..wsi.metadata import WSIMetadata

log = logging.getLogger(__name__)

__all__ = [
    "build_wsi_metadata_from_qpproj_image",
    "extract_qpproj_image_metadata",
    "infer_objective_from_mpp",
    "merge_slide_metadata",
    "normalize_slide_metadata",
    "resolve_slide_metadata",
    "upsert_imported_wsi_metadata",
]


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _normalize_length_to_um(value: Any, unit: Any) -> float | None:
    numeric = _as_float(value)
    if numeric is None:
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

    # Heuristic fallback: WSI pixel sizes in µm are normally ~0.05-10.0.
    # Values in the 1e-7 range are commonly meters from BioFormats/QuPath.
    if 0 < numeric < 1e-3:
        return numeric * 1_000_000.0
    return numeric


def _as_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def infer_objective_from_mpp(mpp: float | None, *, tolerance: float = 0.08) -> int | None:
    if mpp is None or mpp <= 0:
        return None
    candidates = {40: 0.25, 20: 0.50, 10: 1.00, 4: 2.50}
    best_label: int | None = None
    best_diff = float("inf")
    for label, ref_mpp in candidates.items():
        diff = abs(float(mpp) - ref_mpp)
        if diff < best_diff:
            best_diff = diff
            best_label = label
    return best_label if best_diff <= tolerance else None


def extract_qpproj_image_metadata(image_entry: dict[str, Any]) -> dict[str, Any]:
    server_builder = image_entry.get("serverBuilder") or {}
    meta = server_builder.get("metadata") or {}
    pixel_cal = meta.get("pixelCalibration") or {}
    pixel_width = pixel_cal.get("pixelWidth") or {}
    pixel_height = pixel_cal.get("pixelHeight") or {}
    levels = meta.get("levels") or []

    level_downsamples: list[float] = []
    if isinstance(levels, list):
        for level in levels:
            if not isinstance(level, dict):
                continue
            downsample = _as_float(level.get("downsample"))
            if downsample is not None:
                level_downsamples.append(downsample)

    if not level_downsamples:
        level_downsamples = [1.0]

    width = _as_int(meta.get("width"))
    height = _as_int(meta.get("height"))
    pixel_size_x = _normalize_length_to_um(pixel_width.get("value"), pixel_width.get("unit"))
    pixel_size_y = _normalize_length_to_um(pixel_height.get("value"), pixel_height.get("unit"))
    objective_magnification = _as_float(meta.get("magnification"))
    preferred_tile_width = _as_int(meta.get("preferredTileWidth"))
    preferred_tile_height = _as_int(meta.get("preferredTileHeight"))

    return {
        "width": width,
        "height": height,
        "pixel_size_x": pixel_size_x,
        "pixel_size_y": pixel_size_y,
        "objective_magnification": objective_magnification,
        "level_downsamples": level_downsamples,
        "preferred_tile_width": preferred_tile_width,
        "preferred_tile_height": preferred_tile_height,
        "raw_metadata": meta if isinstance(meta, dict) else {},
    }


def build_wsi_metadata_from_qpproj_image(image_entry: dict[str, Any]) -> WSIMetadata | None:
    parsed = extract_qpproj_image_metadata(image_entry)
    width = parsed["width"]
    height = parsed["height"]
    pixel_size_x = parsed["pixel_size_x"]
    pixel_size_y = parsed["pixel_size_y"]
    if width is None or height is None or pixel_size_x is None or pixel_size_y is None:
        return None

    objective = parsed["objective_magnification"]
    magnification_levels: list[int] = []
    if objective is not None:
        magnification_levels.append(int(round(objective)))
    else:
        inferred = infer_objective_from_mpp(pixel_size_x)
        if inferred is not None:
            magnification_levels.append(inferred)

    additional_metadata = dict(parsed["raw_metadata"])
    if objective is not None:
        additional_metadata["objective_magnification"] = objective
    if parsed["preferred_tile_width"] is not None:
        additional_metadata["preferred_tile_width"] = parsed["preferred_tile_width"]
    if parsed["preferred_tile_height"] is not None:
        additional_metadata["preferred_tile_height"] = parsed["preferred_tile_height"]

    return WSIMetadata(
        width=width,
        height=height,
        pixel_size_x=pixel_size_x,
        pixel_size_y=pixel_size_y,
        magnification_levels=magnification_levels,
        format_type="qpproj",
        level_downsamples=list(parsed["level_downsamples"]),
        additional_metadata=additional_metadata,
    )


def upsert_imported_wsi_metadata(
    session: Session,
    *,
    wsi_id: int,
    image_entry: dict[str, Any],
    source_type: str = "qpproj",
) -> WsiImportedMetadata:
    parsed = extract_qpproj_image_metadata(image_entry)
    row = session.query(WsiImportedMetadata).filter_by(wsi_id=int(wsi_id)).first()
    if row is None:
        row = WsiImportedMetadata(wsi_id=int(wsi_id))
        session.add(row)

    row.source_type = str(source_type)
    row.width = parsed["width"]
    row.height = parsed["height"]
    row.pixel_size_x = parsed["pixel_size_x"]
    row.pixel_size_y = parsed["pixel_size_y"]
    row.objective_magnification = parsed["objective_magnification"]
    row.level_downsamples_json = json.dumps(parsed["level_downsamples"])
    row.preferred_tile_width = parsed["preferred_tile_width"]
    row.preferred_tile_height = parsed["preferred_tile_height"]
    row.raw_metadata_json = json.dumps(parsed["raw_metadata"])
    return row


def _metadata_from_imported_row(row: WsiImportedMetadata | None) -> WSIMetadata | None:
    if row is None:
        return None
    width = row.width
    height = row.height
    pixel_size_x = row.pixel_size_x
    pixel_size_y = row.pixel_size_y
    if width is None or height is None or pixel_size_x is None or pixel_size_y is None:
        return None

    raw_metadata = row.get_raw_metadata()
    magnification_levels: list[int] = []
    if row.objective_magnification is not None and row.objective_magnification > 0:
        magnification_levels.append(int(round(row.objective_magnification)))
    else:
        inferred = infer_objective_from_mpp(pixel_size_x)
        if inferred is not None:
            magnification_levels.append(inferred)

    if row.objective_magnification is not None:
        raw_metadata.setdefault("objective_magnification", row.objective_magnification)
    if row.pixel_size_x is not None:
        raw_metadata.setdefault("pixel_size_x", row.pixel_size_x)
    if row.pixel_size_y is not None:
        raw_metadata.setdefault("pixel_size_y", row.pixel_size_y)
    if row.preferred_tile_width is not None:
        raw_metadata.setdefault("preferred_tile_width", row.preferred_tile_width)
    if row.preferred_tile_height is not None:
        raw_metadata.setdefault("preferred_tile_height", row.preferred_tile_height)
    if row.source_type:
        raw_metadata.setdefault("metadata_source", row.source_type)

    level_downsamples = row.get_level_downsamples() or [1.0]

    return normalize_slide_metadata(WSIMetadata(
        width=int(width),
        height=int(height),
        pixel_size_x=float(pixel_size_x),
        pixel_size_y=float(pixel_size_y),
        magnification_levels=magnification_levels,
        format_type=row.source_type or "qpproj",
        level_downsamples=level_downsamples,
        additional_metadata=raw_metadata,
    ))


def _metadata_additional_map(meta: WSIMetadata | None) -> dict[str, Any]:
    if meta is None:
        return {}
    add = getattr(meta, "additional_metadata", None)
    if isinstance(add, dict):
        return dict(add)
    extras = getattr(meta, "extras", None)
    return dict(extras) if isinstance(extras, dict) else {}


def normalize_slide_metadata(meta: WSIMetadata | None) -> WSIMetadata | None:
    if meta is None:
        return None

    add = _metadata_additional_map(meta)
    raw_px = _normalize_length_to_um(getattr(meta, "pixel_size_x", None), None)
    raw_py = _normalize_length_to_um(getattr(meta, "pixel_size_y", None), None)

    if raw_px is None or raw_py is None:
        pixel_cal = add.get("pixelCalibration") if isinstance(add, dict) else None
        if isinstance(pixel_cal, dict):
            pw = pixel_cal.get("pixelWidth") or {}
            ph = pixel_cal.get("pixelHeight") or {}
            raw_px = raw_px or _normalize_length_to_um(pw.get("value"), pw.get("unit"))
            raw_py = raw_py or _normalize_length_to_um(ph.get("value"), ph.get("unit"))

    raw_px = raw_px or _normalize_length_to_um(add.get("pixel_size_x"), None)
    raw_py = raw_py or _normalize_length_to_um(add.get("pixel_size_y"), None)

    if raw_px is not None:
        add["pixel_size_x"] = raw_px
    if raw_py is not None:
        add["pixel_size_y"] = raw_py

    magnifications = list(getattr(meta, "magnification_levels", []) or [])
    explicit_mag = _as_float(add.get("objective_magnification") or add.get("magnification"))
    if not magnifications:
        if explicit_mag is not None:
            magnifications = [int(round(explicit_mag))]
            add["objective_magnification"] = explicit_mag
            add["objective_inferred"] = False
        else:
            inferred = infer_objective_from_mpp(raw_px)
            if inferred is not None:
                magnifications = [inferred]
                add["objective_inferred"] = True
    elif explicit_mag is not None:
        add["objective_magnification"] = explicit_mag
        add["objective_inferred"] = False

    return WSIMetadata(
        width=int(getattr(meta, "width", 0)),
        height=int(getattr(meta, "height", 0)),
        pixel_size_x=float(raw_px) if raw_px is not None else 0.0,
        pixel_size_y=float(raw_py) if raw_py is not None else 0.0,
        magnification_levels=magnifications,
        format_type=str(getattr(meta, "format_type", "") or "unknown"),
        level_downsamples=list(getattr(meta, "level_downsamples", []) or [1.0]),
        additional_metadata=add,
    )


def _has_useful_physical_metadata(meta: WSIMetadata | None) -> bool:
    meta = normalize_slide_metadata(meta)
    if meta is None:
        return False
    pixel_size_x = float(getattr(meta, "pixel_size_x", 0.0) or 0.0)
    pixel_size_y = float(getattr(meta, "pixel_size_y", 0.0) or 0.0)
    return pixel_size_x > 0 and pixel_size_y > 0


def merge_slide_metadata(primary: WSIMetadata | None, fallback: WSIMetadata | None) -> WSIMetadata | None:
    primary = normalize_slide_metadata(primary)
    fallback = normalize_slide_metadata(fallback)
    if primary is None:
        return fallback
    if fallback is None:
        return primary

    primary_add = dict(getattr(primary, "additional_metadata", {}) or {})
    fallback_add = dict(getattr(fallback, "additional_metadata", {}) or {})
    merged_add = dict(fallback_add)
    merged_add.update({k: v for k, v in primary_add.items() if v not in (None, "", [], {})})

    pixel_size_x = float(getattr(primary, "pixel_size_x", 0.0) or 0.0)
    pixel_size_y = float(getattr(primary, "pixel_size_y", 0.0) or 0.0)
    if pixel_size_x <= 0:
        pixel_size_x = float(getattr(fallback, "pixel_size_x", 0.0) or 0.0)
    if pixel_size_y <= 0:
        pixel_size_y = float(getattr(fallback, "pixel_size_y", 0.0) or 0.0)

    levels = list(getattr(primary, "level_downsamples", []) or [])
    if not levels:
        levels = list(getattr(fallback, "level_downsamples", []) or [])
    if not levels:
        levels = [1.0]

    magnifications = list(getattr(primary, "magnification_levels", []) or [])
    if not magnifications:
        magnifications = list(getattr(fallback, "magnification_levels", []) or [])
    elif primary_add.get("objective_inferred") and fallback_add.get("objective_magnification"):
        magnifications = list(getattr(fallback, "magnification_levels", []) or []) or magnifications
        merged_add["objective_magnification"] = fallback_add.get("objective_magnification")
        merged_add["objective_inferred"] = False

    format_type = getattr(primary, "format_type", "") or getattr(fallback, "format_type", "") or "unknown"
    width = int(getattr(primary, "width", 0) or 0) or int(getattr(fallback, "width", 0) or 0)
    height = int(getattr(primary, "height", 0) or 0) or int(getattr(fallback, "height", 0) or 0)

    return WSIMetadata(
        width=width,
        height=height,
        pixel_size_x=pixel_size_x,
        pixel_size_y=pixel_size_y,
        magnification_levels=magnifications,
        format_type=format_type,
        level_downsamples=levels,
        additional_metadata=merged_add,
    )


def resolve_slide_metadata(
    *,
    session: Session | None,
    wsi_id: int | None,
    wsi_path: str | None,
) -> tuple[Optional[WSIMetadata], str]:
    live_meta: WSIMetadata | None = None
    if wsi_path:
        try:
            importer = WSIImporter(wsi_path, lazy=True)
            importer.open()
            live_meta = normalize_slide_metadata(importer.metadata)
            importer.close()
        except Exception:
            log.debug("Could not read live WSI metadata for %s", wsi_path, exc_info=True)

    imported_meta: WSIMetadata | None = None
    imported_source = "unknown"
    if session is not None and wsi_id is not None:
        try:
            row = session.query(WsiImportedMetadata).filter_by(wsi_id=int(wsi_id)).first()
        except Exception:
            log.debug("Could not read imported metadata for wsi_id=%s", wsi_id, exc_info=True)
            row = None
        imported_meta = _metadata_from_imported_row(row)
        imported_source = getattr(row, "source_type", "imported") or "imported"

    if live_meta is not None:
        if imported_meta is not None:
            merged = merge_slide_metadata(live_meta, imported_meta)
            if merged is not None and imported_source != "unknown":
                add = dict(getattr(merged, "additional_metadata", {}) or {})
                add.setdefault(
                    "metadata_source",
                    "wsi_file+" + imported_source if _has_useful_physical_metadata(live_meta) else imported_source,
                )
                merged.additional_metadata = add
            if merged is not None:
                return merged, "wsi_file" if _has_useful_physical_metadata(live_meta) else imported_source
        return live_meta, "wsi_file"

    if imported_meta is not None:
        return imported_meta, imported_source

    return None, "unknown"
