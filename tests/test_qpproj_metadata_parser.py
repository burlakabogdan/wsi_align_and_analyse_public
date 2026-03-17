from __future__ import annotations

import json

import pytest

from wsi_align_and_analyse.logic.wsi_metadata import (
    build_wsi_metadata_from_qpproj_image,
    extract_qpproj_image_metadata,
    infer_objective_from_mpp,
    normalize_slide_metadata,
    resolve_slide_metadata,
    upsert_imported_wsi_metadata,
)
from wsi_align_and_analyse.wsi.importer import WSIImporter


def _image_entry() -> dict:
    return {
        "serverBuilder": {
            "metadata": {
                "name": "slide_20x",
                "width": 63414,
                "height": 64215,
                "levels": [
                    {"downsample": 1.0, "width": 63414, "height": 64215},
                    {"downsample": 2.0, "width": 31707, "height": 32108},
                    {"downsample": 4.0, "width": 15854, "height": 16054},
                ],
                "pixelCalibration": {
                    "pixelWidth": {"value": 0.273629605377999, "unit": "µm"},
                    "pixelHeight": {"value": 0.27362779392964287, "unit": "µm"},
                },
                "magnification": 20.0,
                "preferredTileWidth": 512,
                "preferredTileHeight": 512,
            }
        },
        "imageName": "slide_20x.vsi",
        "metadata": {},
    }


def test_extract_qpproj_image_metadata_reads_server_builder_metadata() -> None:
    parsed = extract_qpproj_image_metadata(_image_entry())

    assert parsed["width"] == 63414
    assert parsed["height"] == 64215
    assert parsed["pixel_size_x"] == 0.273629605377999
    assert parsed["pixel_size_y"] == 0.27362779392964287
    assert parsed["objective_magnification"] == 20.0
    assert parsed["level_downsamples"] == [1.0, 2.0, 4.0]
    assert parsed["preferred_tile_width"] == 512
    assert parsed["preferred_tile_height"] == 512


def test_build_wsi_metadata_from_qpproj_image_returns_wsimetadata() -> None:
    meta = build_wsi_metadata_from_qpproj_image(_image_entry())

    assert meta is not None
    assert meta.width == 63414
    assert meta.height == 64215
    assert meta.pixel_size_x == 0.273629605377999
    assert meta.pixel_size_y == 0.27362779392964287
    assert meta.magnification_levels == [20]
    assert meta.level_downsamples == [1.0, 2.0, 4.0]
    assert meta.additional_metadata["preferred_tile_width"] == 512


def test_importer_extract_qpproj_metadata_matches_real_qupath_structure(tmp_path) -> None:
    project_path = tmp_path / "project.qpproj"
    project_json = {"images": [_image_entry()]}
    project_path.write_text(json.dumps(project_json), encoding="utf-8")

    importer = WSIImporter(project_path, lazy=True)
    importer.open()

    assert importer.metadata is not None
    assert importer.metadata.width == 63414
    assert importer.metadata.height == 64215
    assert importer.metadata.pixel_size_x == 0.273629605377999
    assert importer.metadata.pixel_size_y == 0.27362779392964287
    assert importer.metadata.magnification_levels == [20]
    assert importer.metadata.level_downsamples == [1.0, 2.0, 4.0]


def test_infer_objective_from_mpp_handles_standard_20x_value() -> None:
    assert infer_objective_from_mpp(0.50) == 20


def test_extract_qpproj_image_metadata_converts_meter_units_to_microns() -> None:
    entry = _image_entry()
    entry["serverBuilder"]["metadata"]["pixelCalibration"]["pixelWidth"] = {
        "value": 2.73629605377999e-07,
        "unit": "m",
    }
    entry["serverBuilder"]["metadata"]["pixelCalibration"]["pixelHeight"] = {
        "value": 2.7362779392964287e-07,
        "unit": "m",
    }

    parsed = extract_qpproj_image_metadata(entry)

    assert parsed["pixel_size_x"] == pytest.approx(0.273629605377999)
    assert parsed["pixel_size_y"] == pytest.approx(0.27362779392964287)


def test_resolve_slide_metadata_falls_back_to_qpproj_when_live_metadata_has_zero_mpp(
    monkeypatch,
    db_session,
) -> None:
    image_entry = _image_entry()
    upsert_imported_wsi_metadata(db_session, wsi_id=11, image_entry=image_entry)
    db_session.flush()

    class _FakeImporter:
        def __init__(self, _path, lazy=True):
            self.metadata = type(
                "_Meta",
                (),
                {
                    "width": 63414,
                    "height": 64215,
                    "pixel_size_x": 0.0,
                    "pixel_size_y": 0.0,
                    "magnification_levels": [],
                    "format_type": "vsi",
                    "level_downsamples": [1.0],
                    "additional_metadata": {},
                },
            )()

        def open(self):
            return None

        def close(self):
            return None

    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.wsi_metadata.WSIImporter",
        _FakeImporter,
    )

    meta, source = resolve_slide_metadata(
        session=db_session,
        wsi_id=11,
        wsi_path="fake.vsi",
    )

    assert meta is not None
    assert source == "qpproj"
    assert meta.pixel_size_x == 0.273629605377999
    assert meta.pixel_size_y == 0.27362779392964287
    assert meta.magnification_levels == [20]


def test_normalize_slide_metadata_converts_meter_scale_live_values() -> None:
    meta = build_wsi_metadata_from_qpproj_image(_image_entry())
    assert meta is not None
    live_like = type(meta)(
        width=meta.width,
        height=meta.height,
        pixel_size_x=2.73629605377999e-07,
        pixel_size_y=2.7362779392964287e-07,
        magnification_levels=[],
        format_type="vsi",
        level_downsamples=[1.0, 2.0],
        additional_metadata={"magnification": 20.0},
    )

    normalized = normalize_slide_metadata(live_like)

    assert normalized is not None
    assert normalized.pixel_size_x == pytest.approx(0.273629605377999)
    assert normalized.pixel_size_y == pytest.approx(0.27362779392964287)
    assert normalized.magnification_levels == [20]


def test_merge_slide_metadata_prefers_explicit_objective_over_inferred_live_value() -> None:
    imported = build_wsi_metadata_from_qpproj_image(_image_entry())
    assert imported is not None
    live_like = type(imported)(
        width=imported.width,
        height=imported.height,
        pixel_size_x=0.273629605377999,
        pixel_size_y=0.27362779392964287,
        magnification_levels=[],
        format_type="vsi",
        level_downsamples=[1.0, 2.0],
        additional_metadata={},
    )

    from wsi_align_and_analyse.logic.wsi_metadata import merge_slide_metadata

    merged = merge_slide_metadata(live_like, imported)

    assert merged is not None
    assert merged.magnification_levels == [20]
    assert merged.additional_metadata.get("objective_magnification") == 20.0
