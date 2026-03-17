from __future__ import annotations

import json
from pathlib import Path

from wsi_align_and_analyse.db.database_manager import DatabaseManager
from wsi_align_and_analyse.db.models import WsiFile, WsiImportedMetadata
from wsi_align_and_analyse.logic.project_manager import ProjectManager


def _write_qupath_project(project_dir: Path, slide_path: Path) -> Path:
    project_path = project_dir / "project.qpproj"
    project_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "imageName": slide_path.name,
                        "imageUri": slide_path.as_uri(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return project_path


def _write_qupath_project_with_metadata(project_dir: Path, slide_path: Path) -> Path:
    project_path = project_dir / "project.qpproj"
    project_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "imageName": slide_path.name,
                        "serverBuilder": {
                            "uri": slide_path.as_uri(),
                            "metadata": {
                                "width": 63414,
                                "height": 64215,
                                "levels": [
                                    {"downsample": 1.0, "width": 63414, "height": 64215},
                                    {"downsample": 2.0, "width": 31707, "height": 32108},
                                ],
                                "pixelCalibration": {
                                    "pixelWidth": {"value": 0.273629605377999, "unit": "µm"},
                                    "pixelHeight": {"value": 0.27362779392964287, "unit": "µm"},
                                },
                                "magnification": 20.0,
                                "preferredTileWidth": 512,
                                "preferredTileHeight": 512,
                            },
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return project_path


def test_import_qupath_project_skips_geojson_parsing_when_features_disabled(
    tmp_path: Path,
) -> None:
    slide_path = tmp_path / "slide_01.svs"
    slide_path.write_text("dummy slide", encoding="utf-8")

    project_dir = tmp_path / "qupath"
    project_dir.mkdir()
    project_path = _write_qupath_project(project_dir, slide_path)

    # This file should be ignored when the menu import only creates WSI rows.
    (project_dir / f"{slide_path.stem}.geojson").write_text(
        "{ definitely not valid json }",
        encoding="utf-8",
    )

    db_manager = DatabaseManager(tmp_path / "data")
    try:
        project_manager = ProjectManager(db_manager)
        project = project_manager.import_qupath_project(
            project_path,
            import_features=False,
        )

        assert project is not None
        imported = db_manager.project_session.query(WsiFile).all()
        assert len(imported) == 1
        assert imported[0].path == str(slide_path.resolve())
    finally:
        db_manager.close_all()


def test_import_qupath_project_caches_metadata_from_qpproj(tmp_path: Path) -> None:
    slide_path = tmp_path / "slide_20x.vsi"
    slide_path.write_text("dummy slide", encoding="utf-8")

    project_dir = tmp_path / "qupath"
    project_dir.mkdir()
    project_path = _write_qupath_project_with_metadata(project_dir, slide_path)

    db_manager = DatabaseManager(tmp_path / "data")
    try:
        project_manager = ProjectManager(db_manager)
        project = project_manager.import_qupath_project(
            project_path,
            import_features=False,
        )

        assert project is not None
        imported = db_manager.project_session.query(WsiFile).all()
        assert len(imported) == 1

        cached = db_manager.project_session.query(WsiImportedMetadata).one()
        assert cached.wsi_id == imported[0].id
        assert cached.pixel_size_x == 0.273629605377999
        assert cached.pixel_size_y == 0.27362779392964287
        assert cached.objective_magnification == 20.0
        assert cached.width == 63414
        assert cached.height == 64215
        assert cached.preferred_tile_width == 512
        assert cached.preferred_tile_height == 512
        assert cached.get_level_downsamples() == [1.0, 2.0]
    finally:
        db_manager.close_all()
