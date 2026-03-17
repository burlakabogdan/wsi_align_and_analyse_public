from __future__ import annotations

import json
from decimal import Decimal

import pytest

from wsi_align_and_analyse.db import models as m
from wsi_align_and_analyse.logic.export_service_geojson import ExportService
from wsi_align_and_analyse.logic.geojson_guard import sanitize_geojson_geometry
from wsi_align_and_analyse.logic.transfer_service import TransferService


def _polygon(x0: float = 0.0, y0: float = 0.0) -> dict:
    return {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x0 + 2.0, y0], [x0 + 2.0, y0 + 2.0], [x0, y0 + 2.0], [x0, y0]]],
    }


def test_sanitize_geojson_geometry_closes_ring() -> None:
    res = sanitize_geojson_geometry(
        {
            "type": "Polygon",
            "coordinates": [[[10, 10], [20, 10], [20, 20], [10, 20]]],
        }
    )
    assert res.geometry is not None
    ring = res.geometry["coordinates"][0]
    assert ring[0] == ring[-1]
    assert res.repaired is True


def test_sanitize_geojson_geometry_accepts_decimal_coords() -> None:
    res = sanitize_geojson_geometry(
        {
            "type": "Polygon",
            "coordinates": [[[Decimal("1.0"), Decimal("1.0")], [Decimal("2.0"), Decimal("1.0")], [Decimal("2.0"), Decimal("2.0")], [Decimal("1.0"), Decimal("2.0")]]],
        }
    )
    assert res.geometry is not None
    assert res.geometry["coordinates"][0][0] == [1.0, 1.0]


def test_import_geojson_for_wsi_rollback_on_strict_drop(project_manager, db_session, tmp_path) -> None:
    project = m.Project(name="P", status="active", version=1, is_deleted=False)
    db_session.add(project)
    db_session.flush()
    wsi = m.WsiFile(path="slide.svs", project_id=project.id)
    db_session.add(wsi)
    db_session.flush()

    existing = m.Feature(
        wsi_id=wsi.id,
        object_type="cell",
        class_name="Tumor",
        geometry_json=json.dumps(_polygon()),
    )
    db_session.add(existing)
    db_session.commit()

    in_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "c-1",
                "geometry": _polygon(10.0, 10.0),
                "properties": {
                    "objectType": "cell",
                    "classification": {"name": "Other", "color": [255, 0, 0]},
                },
            }
        ],
    }
    geo_path = tmp_path / "cells.geojson"
    geo_path.write_text(json.dumps(in_geojson), encoding="utf-8")

    ok = project_manager.import_geojson_for_wsi(
        wsi.id,
        geo_path,
        allowed_classes={"tumor"},
        loss_mode="strict",
    )
    assert ok is False

    rows = db_session.query(m.Feature).filter(m.Feature.wsi_id == wsi.id).all()
    assert len(rows) == 1
    assert rows[0].class_name == "Tumor"


def test_transfer_strict_rejects_overlap_skip(db_session) -> None:
    project = m.Project(name="P2", status="active", version=1, is_deleted=False)
    db_session.add(project)
    db_session.flush()
    src = m.WsiFile(path="src.svs", project_id=project.id)
    tgt = m.WsiFile(path="tgt.svs", project_id=project.id)
    db_session.add_all([src, tgt])
    db_session.flush()

    cell = m.Feature(
        wsi_id=src.id,
        object_type="cell",
        class_name="Tumor",
        geometry_json=json.dumps(_polygon()),
        nucleus_json=None,
        guid_qupath="cell-1",
    )
    db_session.add(cell)
    db_session.commit()

    svc = TransferService(db_session)
    with pytest.raises(ValueError, match="strict mode forbids skip_overlapping_cells"):
        svc.transfer(
            source_wsi_ids=[src.id],
            target_wsi_id=tgt.id,
            skip_overlapping_cells=True,
            loss_mode="strict",
        )


def test_export_strict_rejects_class_filter_cell_drop(db_session, tmp_path) -> None:
    project = m.Project(name="P3", status="active", version=1, is_deleted=False)
    db_session.add(project)
    db_session.flush()
    wsi = m.WsiFile(path="x.svs", project_id=project.id)
    db_session.add(wsi)
    db_session.flush()
    cell = m.Feature(
        wsi_id=wsi.id,
        object_type="cell",
        class_name="Tumor",
        classification_color=[0, 255, 0],
        geometry_json=json.dumps(_polygon()),
        guid_qupath="g-1",
    )
    db_session.add(cell)
    db_session.commit()

    svc = ExportService(db_session)
    with pytest.raises(ValueError, match="strict mode forbids class-filter"):
        svc.export_geojson(
            wsi.id,
            tmp_path,
            allowed_classes={"Negative"},
            loss_mode="strict",
        )
