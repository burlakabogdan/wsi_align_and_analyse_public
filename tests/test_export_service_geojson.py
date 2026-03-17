from __future__ import annotations

import orjson as json

from wsi_align_and_analyse.logic.export_service_geojson import ExportService


def test_build_geometry_closes_unclosed_polygon_ring() -> None:
    svc = ExportService(session=None)  # type: ignore[arg-type]

    geometry = svc._build_geometry(
        {
            "type": "Polygon",
            "coordinates": [[[10, 10], [20, 10], [20, 20], [10, 20]]],
        }
    )

    ring = geometry["coordinates"][0]
    assert ring[0] == ring[-1]
    assert len(ring) == 5


def test_create_feature_preserves_linestring_geometry_type() -> None:
    svc = ExportService(session=None)  # type: ignore[arg-type]

    line_geom = {
        "type": "LineString",
        "coordinates": [[10, 10], [15, 15], [20, 20]],
    }
    feature = svc._create_feature(
        id="f-1",
        object_type="annotation",
        classification_name="Line",
        color=[255, 0, 0],
        coordinates=json.dumps(line_geom).decode("utf-8"),
        nucleus_coords="",
    )

    assert feature["geometry"]["type"] == "LineString"
    assert feature["geometry"]["coordinates"] == line_geom["coordinates"]


def test_create_cell_feature_skips_empty_nucleus_geometry() -> None:
    svc = ExportService(session=None)  # type: ignore[arg-type]

    polygon = {
        "type": "Polygon",
        "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
    }
    feature = svc._create_feature(
        id="f-2",
        object_type="cell",
        classification_name="Tumor",
        color=[0, 255, 0],
        coordinates=json.dumps(polygon).decode("utf-8"),
        nucleus_coords="",
    )

    assert "nucleusGeometry" not in feature
