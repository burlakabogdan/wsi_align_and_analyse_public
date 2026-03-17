from __future__ import annotations

import json

import pytest

from wsi_align_and_analyse.db.models import Feature, FeatureMeasurement, FeaturePoint, Project, WsiFile
from wsi_align_and_analyse.logic.feature_repository import FeatureRepository


def _seed_project_with_pair(db_session):
    project = Project(name="p")
    db_session.add(project)
    db_session.flush()

    donor = WsiFile(path="donor.svs", project_id=project.id)
    target = WsiFile(path="target.svs", project_id=project.id)
    db_session.add_all([donor, target])
    db_session.flush()
    return donor, target


def test_get_features_as_dicts_parses_transferred_polygon_with_3d_coords(db_session) -> None:
    donor, target = _seed_project_with_pair(db_session)

    db_session.add(
        Feature(
            wsi_id=target.id,
            object_type="annotation",
            class_name="Orig",
            exported_class_name="Transferred",
            classification_color=[120, 120, 120],
            exported_classification_color=[255, 20, 20],
            geometry_json=None,
            exported_geometry_json=json.dumps(
                {
                    "type": "Polygon",
                    "coordinates": [
                        [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 0, 0]],
                    ],
                }
            ),
            is_transferred=True,
            transferred_from_wsi_id=donor.id,
        )
    )
    db_session.flush()

    repo = FeatureRepository(db_session)
    features = repo.get_features_as_dicts(target.id)

    assert len(features) == 1
    assert features[0]["class_name"] == "Transferred"
    assert len(features[0]["rings"]) == 1
    assert len(features[0]["rings"][0]) == 4


def test_get_features_as_dicts_parses_transferred_featurecollection_geometry(db_session) -> None:
    donor, target = _seed_project_with_pair(db_session)

    db_session.add(
        Feature(
            wsi_id=target.id,
            object_type="annotation",
            class_name="Orig",
            exported_class_name="TransferredFC",
            classification_color=[120, 120, 120],
            exported_classification_color=[5, 200, 5],
            geometry_json=None,
            exported_geometry_json=json.dumps(
                {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [
                                    [[1, 1, 0], [4, 1, 0], [4, 4, 0], [1, 1, 0]],
                                ],
                            },
                        }
                    ],
                }
            ),
            is_transferred=True,
            transferred_from_wsi_id=donor.id,
        )
    )
    db_session.flush()

    repo = FeatureRepository(db_session)
    features = repo.get_features_as_dicts(target.id)

    assert len(features) == 1
    assert features[0]["class_name"] == "TransferredFC"
    assert len(features[0]["rings"]) == 1
    assert len(features[0]["rings"][0]) == 4


def test_get_wsi_classes_falls_back_to_class_name_for_transferred_rows(db_session) -> None:
    donor, target = _seed_project_with_pair(db_session)

    db_session.add(
        Feature(
            wsi_id=target.id,
            object_type="annotation",
            class_name="Tumor",
            exported_class_name=None,
            classification_color=[10, 20, 30],
            exported_classification_color=None,
            geometry_json='{"type":"Point","coordinates":[1,2]}',
            is_transferred=True,
            transferred_from_wsi_id=donor.id,
        )
    )
    db_session.flush()

    repo = FeatureRepository(db_session)
    classes = repo.get_wsi_classes(target.id)
    names = {c["name"] for c in classes}

    assert "Tumor" in names


def test_get_features_as_dicts_includes_points_only_transferred_rows(db_session) -> None:
    donor, target = _seed_project_with_pair(db_session)

    feature = Feature(
        wsi_id=target.id,
        object_type="annotation",
        class_name="Orig",
        exported_class_name="Transferred",
        is_transferred=True,
        transferred_from_wsi_id=donor.id,
        geometry_json=None,
        exported_geometry_json=None,
    )
    db_session.add(feature)
    db_session.flush()

    db_session.add_all(
        [
            FeaturePoint(feature_id=feature.id, seq=0, is_nucleus=False, x_orig=1.0, y_orig=1.0, x_aligned=11.0, y_aligned=11.0),
            FeaturePoint(feature_id=feature.id, seq=1, is_nucleus=False, x_orig=2.0, y_orig=1.0, x_aligned=12.0, y_aligned=11.0),
            FeaturePoint(feature_id=feature.id, seq=2, is_nucleus=False, x_orig=2.0, y_orig=2.0, x_aligned=12.0, y_aligned=12.0),
        ]
    )
    db_session.flush()

    repo = FeatureRepository(db_session)
    features = repo.get_features_as_dicts(target.id)

    assert len(features) == 1
    assert features[0]["class_name"] == "Transferred"
    assert features[0]["coords"] == [(11.0, 11.0), (12.0, 11.0), (12.0, 12.0)]


def test_get_feature_info_returns_base_metadata_and_measurements(
    db_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor, target = _seed_project_with_pair(db_session)

    feature = Feature(
        wsi_id=target.id,
        object_type="annotation",
        class_name="Tumor",
        exported_class_name="TumorTransferred",
        geometry_json=json.dumps({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [0, 0]]]}),
        exported_geometry_json=json.dumps(
            {"type": "Polygon", "coordinates": [[[2, 2], [4, 2], [2, 4], [2, 2]]]}
        ),
        is_transferred=True,
        transferred_from_wsi_id=donor.id,
        guid_qupath="feature-guid-123",
    )
    db_session.add(feature)
    db_session.flush()
    db_session.add_all(
        [
            FeatureMeasurement(feature_id=feature.id, name="Area", value=12.5),
            FeatureMeasurement(feature_id=feature.id, name="Perimeter", value=7.25),
        ]
    )
    db_session.flush()

    repo = FeatureRepository(db_session)
    monkeypatch.setattr(repo, "_get_wsi_pixel_size_um", lambda *_args, **_kwargs: (0.25, 0.5))
    info = repo.get_feature_info(feature.id)

    assert info is not None
    assert info["image"] == "target.svs"
    assert info["object_id"] == "feature-guid-123"
    assert info["name"] == "PathAnnotationObject"
    assert info["class"] == "TumorTransferred"
    assert info["parent"] == "Image"
    assert info["roi"] == "Polygon"
    assert info["exported_class_name"] == "TumorTransferred"
    assert info["transferred_from_wsi_filename"] == "donor.svs"
    assert info["class_name"] == "Tumor"
    assert info["guid_qupath"] == "feature-guid-123"
    assert info["centroid_x"] == pytest.approx(2.6666666667, rel=1e-6)
    assert info["centroid_y"] == pytest.approx(2.6666666667, rel=1e-6)
    assert info["centroid_x_um"] == pytest.approx(0.6666666667, rel=1e-6)
    assert info["centroid_y_um"] == pytest.approx(1.3333333333, rel=1e-6)
    assert [m["name"] for m in info["measurements"]] == ["Area", "Perimeter"]
